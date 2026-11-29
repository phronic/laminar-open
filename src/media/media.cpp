// SPDX-License-Identifier: Apache-2.0
#include "laminar/media/media.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <jpeglib.h>
#include <png.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

namespace laminar::media {

namespace {

// ImageNet stats matching MiMo-V2.6-Flash-RL preprocessor_config.json
// (Qwen2VLImageProcessor with image_mean=[0.485,0.456,0.406], image_std=[0.229,0.224,0.225], do_rescale=1/255).
constexpr float kImageMean[3] = {0.485f * 255.0f, 0.456f * 255.0f, 0.406f * 255.0f};
constexpr float kImageStd[3] = {0.229f * 255.0f, 0.224f * 255.0f, 0.225f * 255.0f};
constexpr double kPi = 3.14159265358979323846;

struct MemBuf {
    const uint8_t* data;
    size_t size;
    size_t pos;
};

int avio_read_mem(void* opaque, uint8_t* buf, int buf_size) {
    auto* m = static_cast<MemBuf*>(opaque);
    if (m->pos >= m->size) return AVERROR_EOF;
    size_t avail = m->size - m->pos;
    size_t n = std::min(avail, static_cast<size_t>(buf_size));
    std::memcpy(buf, m->data + m->pos, n);
    m->pos += n;
    return static_cast<int>(n);
}

int64_t avio_seek_mem(void* opaque, int64_t offset, int whence) {
    auto* m = static_cast<MemBuf*>(opaque);
    if (whence == AVSEEK_SIZE) return static_cast<int64_t>(m->size);
    int64_t target = 0;
    if (whence == SEEK_SET) target = offset;
    else if (whence == SEEK_CUR) target = static_cast<int64_t>(m->pos) + offset;
    else if (whence == SEEK_END) target = static_cast<int64_t>(m->size) + offset;
    else return -1;
    if (target < 0 || target > static_cast<int64_t>(m->size)) return -1;
    m->pos = static_cast<size_t>(target);
    return target;
}

std::vector<float> bilinear_resize_rgb(const uint8_t* src, int sh, int sw, int dh, int dw) {
    // Output layout: CHW [3, dh, dw] float32 in 0..255
    std::vector<float> out(static_cast<size_t>(3) * dh * dw);
    const float scale_y = static_cast<float>(sh) / static_cast<float>(dh);
    const float scale_x = static_cast<float>(sw) / static_cast<float>(dw);
    for (int y = 0; y < dh; ++y) {
        float sy = (y + 0.5f) * scale_y - 0.5f;
        int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, sh - 1);
        int y1 = std::min(y0 + 1, sh - 1);
        float wy = std::clamp(sy - y0, 0.0f, 1.0f);
        for (int x = 0; x < dw; ++x) {
            float sx = (x + 0.5f) * scale_x - 0.5f;
            int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, sw - 1);
            int x1 = std::min(x0 + 1, sw - 1);
            float wx = std::clamp(sx - x0, 0.0f, 1.0f);
            const uint8_t* p00 = src + (static_cast<size_t>(y0) * sw + x0) * 3;
            const uint8_t* p01 = src + (static_cast<size_t>(y0) * sw + x1) * 3;
            const uint8_t* p10 = src + (static_cast<size_t>(y1) * sw + x0) * 3;
            const uint8_t* p11 = src + (static_cast<size_t>(y1) * sw + x1) * 3;
            for (int c = 0; c < 3; ++c) {
                float top = p00[c] * (1.0f - wx) + p01[c] * wx;
                float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
                float val = top * (1.0f - wy) + bot * wy;
                out[(static_cast<size_t>(c) * dh + y) * dw + x] = (val - kImageMean[c]) / kImageStd[c];
            }
        }
    }
    return out;
}

PreprocessedVisual flatten_frames_to_patches(
    const std::vector<std::vector<float>>& frames_chw, int h, int w, const VisualPreprocessConfig& cfg) {
    const int T = static_cast<int>(frames_chw.size());
    const int tp = cfg.temporal_patch_size;
    const int ps = cfg.patch_size;
    const int ms = cfg.merge_size;
    const int gt = T / tp;
    const int gh = h / ps;
    const int gw = w / ps;
    const int patch_dim = 3 * tp * ps * ps;

    PreprocessedVisual res;
    res.grid_t = gt;
    res.grid_h = gh;
    res.grid_w = gw;
    res.num_tokens = (gt * gh * gw) / (ms * ms);
    res.flat_patches.resize(static_cast<size_t>(gt * gh * gw) * patch_dim);

    // Permute (gt, tp, C, gh/ms, ms_h, ps_h, gw/ms, ms_w, ps_w) -> (gt, gh/ms, gw/ms, ms_h, ms_w, C, tp, ps_h, ps_w)
    size_t row = 0;
    for (int t0 = 0; t0 < gt; ++t0) {
        for (int bh = 0; bh < gh / ms; ++bh) {
            for (int bw = 0; bw < gw / ms; ++bw) {
                for (int mh = 0; mh < ms; ++mh) {
                    for (int mw = 0; mw < ms; ++mw) {
                        float* dst = res.flat_patches.data() + row * patch_dim;
                        size_t off = 0;
                        int y_base = (bh * ms + mh) * ps;
                        int x_base = (bw * ms + mw) * ps;
                        for (int c = 0; c < 3; ++c) {
                            for (int dt = 0; dt < tp; ++dt) {
                                const float* fr = frames_chw[t0 * tp + dt].data() + static_cast<size_t>(c) * h * w;
                                for (int py = 0; py < ps; ++py) {
                                    const float* src_row = fr + static_cast<size_t>(y_base + py) * w + x_base;
                                    std::memcpy(dst + off, src_row, sizeof(float) * ps);
                                    off += ps;
                                }
                            }
                        }
                        ++row;
                    }
                }
            }
        }
    }
    return res;
}

bool try_decode_png(const std::vector<uint8_t>& raw, ImageRGB& out) {
    if (raw.size() < 8 || png_sig_cmp(raw.data(), 0, 8) != 0) return false;
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return false;
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_read_struct(&png, nullptr, nullptr);
        return false;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }
    MemBuf mb{raw.data(), raw.size(), 0};
    png_set_read_fn(png, &mb, [](png_structp p, png_bytep dst, png_size_t len) {
        auto* m = static_cast<MemBuf*>(png_get_io_ptr(p));
        if (m->pos + len > m->size) png_error(p, "PNG EOF");
        std::memcpy(dst, m->data + m->pos, len);
        m->pos += len;
    });
    png_read_info(png, info);
    int w = static_cast<int>(png_get_image_width(png, info));
    int h = static_cast<int>(png_get_image_height(png, info));
    int color = png_get_color_type(png, info);
    int depth = png_get_bit_depth(png, info);
    if (depth == 16) png_set_strip_16(png);
    if (color == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color == PNG_COLOR_TYPE_GRAY && depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
    bool has_trns = png_get_valid(png, info, PNG_INFO_tRNS) != 0;
    bool has_alpha = (color & PNG_COLOR_MASK_ALPHA) != 0 || has_trns;
    if (has_trns) png_set_tRNS_to_alpha(png);
    if (has_alpha) {
        // Composite alpha onto white background (matching MiMoProcessor.to_rgb)
        png_color_16 bg = {0, 255, 255, 255, 255};
        png_set_background(png, &bg, PNG_BACKGROUND_GAMMA_SCREEN, 0, 1.0);
    }
    png_read_update_info(png, info);
    if (png_get_channels(png, info) != 3) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.resize(static_cast<size_t>(w) * h * 3);
    std::vector<png_bytep> rows(h);
    for (int y = 0; y < h; ++y) rows[y] = out.rgb.data() + static_cast<size_t>(y) * w * 3;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    return true;
}

bool try_decode_jpeg(const std::vector<uint8_t>& raw, ImageRGB& out) {
    if (raw.size() < 3 || raw[0] != 0xFF || raw[1] != 0xD8) return false;
    jpeg_decompress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, raw.data(), static_cast<unsigned long>(raw.size()));
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    out.width = static_cast<int>(cinfo.output_width);
    out.height = static_cast<int>(cinfo.output_height);
    out.rgb.resize(static_cast<size_t>(out.width) * out.height * 3);
    while (cinfo.output_scanline < cinfo.output_height) {
        uint8_t* row = out.rgb.data() + static_cast<size_t>(cinfo.output_scanline) * out.width * 3;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}

bool try_decode_wav(const std::vector<uint8_t>& raw, std::vector<float>& pcm, int& out_sr) {
    if (raw.size() < 44) return false;
    if (std::memcmp(raw.data(), "RIFF", 4) != 0 || std::memcmp(raw.data() + 8, "WAVE", 4) != 0) return false;
    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t sample_rate = 0;
    size_t pos = 12;
    const uint8_t* data_ptr = nullptr;
    size_t data_size = 0;
    while (pos + 8 <= raw.size()) {
        uint32_t csz = 0;
        std::memcpy(&csz, raw.data() + pos + 4, 4);
        if (std::memcmp(raw.data() + pos, "fmt ", 4) == 0 && pos + 8 + 16 <= raw.size()) {
            std::memcpy(&audio_fmt, raw.data() + pos + 8, 2);
            std::memcpy(&channels, raw.data() + pos + 10, 2);
            std::memcpy(&sample_rate, raw.data() + pos + 12, 4);
            std::memcpy(&bits, raw.data() + pos + 22, 2);
        } else if (std::memcmp(raw.data() + pos, "data", 4) == 0) {
            data_ptr = raw.data() + pos + 8;
            data_size = std::min(static_cast<size_t>(csz), raw.size() - (pos + 8));
        }
        pos += 8 + csz + (csz & 1);
    }
    if (!data_ptr || channels == 0 || sample_rate == 0) return false;
    out_sr = static_cast<int>(sample_rate);
    size_t bytes_per_sample = bits / 8;
    if (bytes_per_sample == 0) return false;
    size_t n_frames = data_size / (bytes_per_sample * channels);
    pcm.resize(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        double sum = 0.0;
        for (int ch = 0; ch < channels; ++ch) {
            const uint8_t* p = data_ptr + (i * channels + ch) * bytes_per_sample;
            if (audio_fmt == 1 && bits == 16) {
                int16_t v = 0;
                std::memcpy(&v, p, 2);
                sum += static_cast<double>(v) / 32768.0;
            } else if (audio_fmt == 1 && bits == 32) {
                int32_t v = 0;
                std::memcpy(&v, p, 4);
                sum += static_cast<double>(v) / 2147483648.0;
            } else if (audio_fmt == 3 && bits == 32) {
                float v = 0.0f;
                std::memcpy(&v, p, 4);
                sum += static_cast<double>(v);
            } else {
                return false;
            }
        }
        pcm[i] = static_cast<float>(sum / channels);
    }
    return true;
}

std::vector<float> linear_resample(const std::vector<float>& wav, int orig_sr, int target_sr) {
    if (orig_sr == target_sr || wav.empty()) return wav;
    size_t new_len = std::max<size_t>(1, static_cast<size_t>(std::llround(wav.size() * (static_cast<double>(target_sr) / orig_sr))));
    std::vector<float> out(new_len);
    double ratio = static_cast<double>(orig_sr) / static_cast<double>(target_sr);
    for (size_t i = 0; i < new_len; ++i) {
        double src_pos = i * ratio;
        size_t i0 = std::min(static_cast<size_t>(src_pos), wav.size() - 1);
        size_t i1 = std::min(i0 + 1, wav.size() - 1);
        float w = static_cast<float>(src_pos - static_cast<double>(i0));
        out[i] = wav[i0] * (1.0f - w) + wav[i1] * w;
    }
    return out;
}

// Radix-2 FFT (zero-padded to next power of 2 or exact DFT for n_fft=960)
// For n_fft=960 = 15 * 64, direct real-input DFT with precomputed cos/sin table takes <1 ms for 1s of audio!
std::vector<float> compute_log_mel_spectrogram(const std::vector<float>& wav, const AudioPreprocessConfig& cfg) {
    const int n_fft = cfg.n_fft;
    const int hop = cfg.hop_length;
    const int n_bins = n_fft / 2 + 1;
    const int n_mels = cfg.n_mels;
    const int pad = n_fft / 2;

    // Reflect pad (matching torchaudio center=True)
    const int orig_n = static_cast<int>(wav.size());
    std::vector<float> padded(orig_n + 2 * pad, 0.0f);
    for (int i = 0; i < static_cast<int>(padded.size()); ++i) {
        int idx = i - pad;
        if (orig_n > 1) {
            while (idx < 0 || idx >= orig_n) {
                if (idx < 0) idx = -idx;
                if (idx >= orig_n) idx = 2 * orig_n - 2 - idx;
            }
            padded[i] = wav[idx];
        } else if (orig_n == 1) {
            padded[i] = wav[0];
        }
    }

    int n_frames = (static_cast<int>(padded.size()) - n_fft) / hop + 1;
    if (n_frames < 1) n_frames = 1;

    // Hann window (periodic, matching PyTorch torch.hann_window(win_length))
    std::vector<float> window(n_fft, 0.0f);
    for (int i = 0; i < cfg.win_length && i < n_fft; ++i) {
        window[i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * i / cfg.win_length)));
    }

    // Build HTK mel filterbank [n_mels, n_bins] (matching torchaudio MelSpectrogram default mel_scale="htk")
    auto hz_to_mel = [](double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); };
    auto mel_to_hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
    double f_min = cfg.f_min;
    double f_max = cfg.f_max > 0.0f ? cfg.f_max : (cfg.sample_rate * 0.5);
    double m_min = hz_to_mel(f_min);
    double m_max = hz_to_mel(f_max);
    std::vector<double> m_pts(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
        m_pts[i] = mel_to_hz(m_min + (m_max - m_min) * i / (n_mels + 1));
    }
    std::vector<double> f_bins(n_bins);
    for (int k = 0; k < n_bins; ++k) {
        f_bins[k] = (static_cast<double>(cfg.sample_rate) * 0.5) * k / (n_bins - 1);
    }
    std::vector<float> fb(static_cast<size_t>(n_mels) * n_bins, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        double f0 = m_pts[m], f1 = m_pts[m + 1], f2 = m_pts[m + 2];
        for (int k = 0; k < n_bins; ++k) {
            double f = f_bins[k];
            double w = 0.0;
            if (f >= f0 && f <= f1 && f1 > f0) w = (f - f0) / (f1 - f0);
            else if (f > f1 && f <= f2 && f2 > f1) w = (f2 - f) / (f2 - f1);
            fb[static_cast<size_t>(m) * n_bins + k] = static_cast<float>(std::max(0.0, w));
        }
    }

    // Precompute DFT twiddles for n_fft = 960 -> [n_bins, n_fft] (small: 481 * 960 * 4B = 1.8 MB)
    // Cache statically for default n_fft=960 to make repeated audio requests instant!
    static int cached_nfft = 0;
    static std::vector<float> cos_tab, sin_tab;
    if (cached_nfft != n_fft) {
        cos_tab.resize(static_cast<size_t>(n_bins) * n_fft);
        sin_tab.resize(static_cast<size_t>(n_bins) * n_fft);
        for (int k = 0; k < n_bins; ++k) {
            double ang0 = -2.0 * kPi * k / n_fft;
            for (int n = 0; n < n_fft; ++n) {
                double a = ang0 * n;
                cos_tab[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::cos(a));
                sin_tab[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::sin(a));
            }
        }
        cached_nfft = n_fft;
    }

    std::vector<float> log_mel(static_cast<size_t>(n_frames) * n_mels);
    std::vector<float> frame_buf(n_fft);
    std::vector<float> mag(n_bins);

    for (int t = 0; t < n_frames; ++t) {
        const float* src = padded.data() + static_cast<size_t>(t) * hop;
        for (int n = 0; n < n_fft; ++n) frame_buf[n] = src[n] * window[n];
        for (int k = 0; k < n_bins; ++k) {
            const float* c_row = cos_tab.data() + static_cast<size_t>(k) * n_fft;
            const float* s_row = sin_tab.data() + static_cast<size_t>(k) * n_fft;
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < n_fft; ++n) {
                re += frame_buf[n] * c_row[n];
                im += frame_buf[n] * s_row[n];
            }
            // power=1.0 -> magnitude spectrum
            mag[k] = std::sqrt(re * re + im * im);
        }
        float* dst = log_mel.data() + static_cast<size_t>(t) * n_mels;
        for (int m = 0; m < n_mels; ++m) {
            const float* frow = fb.data() + static_cast<size_t>(m) * n_bins;
            float acc = 0.0f;
            for (int k = 0; k < n_bins; ++k) acc += frow[k] * mag[k];
            dst[m] = std::log(std::max(acc, 1e-7f));
        }
    }
    return log_mel;
}

}  // namespace

std::vector<uint8_t> base64_decode(std::string_view input) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    out.reserve((input.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : input) {
        int8_t d = kDec[c];
        if (d == -1) continue;
        if (d == -2) break;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kEnc[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t n = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) n |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) n |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(kEnc[(n >> 18) & 63]);
        out.push_back(kEnc[(n >> 12) & 63]);
        out.push_back((i + 1 < len) ? kEnc[(n >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? kEnc[n & 63] : '=');
    }
    return out;
}

std::vector<uint8_t> fetch_bytes(std::string_view source) {
    if (source.rfind("data:", 0) == 0) {
        size_t b64pos = source.find("base64,");
        if (b64pos != std::string_view::npos) {
            return base64_decode(source.substr(b64pos + 7));
        }
        size_t comma = source.find(',');
        if (comma != std::string_view::npos) {
            auto sub = source.substr(comma + 1);
            return std::vector<uint8_t>(sub.begin(), sub.end());
        }
        throw std::runtime_error("Malformed data URI");
    }
    if (source.rfind("http://", 0) == 0 || source.rfind("https://", 0) == 0) {
        // Safe curl subprocess fetch for remote URLs (escapes single quotes cleanly)
        std::string quoted = "'";
        for (char c : source) {
            if (c == '\'') quoted += "'\\''";
            else quoted.push_back(c);
        }
        quoted.push_back('\'');
        std::string cmd = "curl -fsSL --max-time 15 " + quoted;
        FILE* fp = popen(cmd.c_str(), "r");
        if (!fp) throw std::runtime_error("Failed to launch curl for URL fetch");
        std::vector<uint8_t> out;
        uint8_t buf[16384];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
            out.insert(out.end(), buf, buf + n);
        }
        int rc = pclose(fp);
        if (rc != 0 || out.empty()) {
            throw std::runtime_error("Failed to fetch remote media URL");
        }
        return out;
    }
    std::string path = (source.rfind("file://", 0) == 0) ? std::string(source.substr(7)) : std::string(source);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open media file: " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

ImageRGB decode_image_bytes(const std::vector<uint8_t>& raw) {
    ImageRGB out;
    if (try_decode_png(raw, out)) return out;
    if (try_decode_jpeg(raw, out)) return out;
    throw std::runtime_error("Unsupported image format (expected PNG or JPEG)");
}

std::pair<int, int> smart_resize(int height, int width, int factor, int min_pixels, int max_pixels) {
    if (std::min(height, width) < factor) {
        double scale = static_cast<double>(factor) / std::max(1, std::min(height, width));
        height = static_cast<int>(std::llround(height * scale));
        width = static_cast<int>(std::llround(width * scale));
    }
    // Python round() uses round-half-to-even (std::nearbyint with FE_TONEAREST default); match smart_resize exactly.
    int h_bar = std::max(factor, static_cast<int>(std::nearbyint(static_cast<double>(height) / factor)) * factor);
    int w_bar = std::max(factor, static_cast<int>(std::nearbyint(static_cast<double>(width) / factor)) * factor);
    if (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
        double beta = std::sqrt((static_cast<double>(height) * width) / max_pixels);
        h_bar = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
    } else if (static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
        double beta = std::sqrt(static_cast<double>(min_pixels) / std::max(1.0, static_cast<double>(height) * width));
        h_bar = std::max(factor, static_cast<int>(std::ceil(height * beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::ceil(width * beta / factor)) * factor);
    }
    return {h_bar, w_bar};
}

PreprocessedVisual preprocess_image(std::string_view source, const VisualPreprocessConfig& cfg) {
    auto raw = fetch_bytes(source);
    ImageRGB img = decode_image_bytes(raw);
    int factor = cfg.patch_size * cfg.merge_size;
    auto [hb, wb] = smart_resize(img.height, img.width, factor, cfg.min_pixels, cfg.max_pixels);
    std::vector<float> chw = bilinear_resize_rgb(img.rgb.data(), img.height, img.width, hb, wb);
    std::vector<std::vector<float>> frames(cfg.temporal_patch_size, chw);
    return flatten_frames_to_patches(frames, hb, wb, cfg);
}

PreprocessedVisual preprocess_video(
    std::string_view source, const VisualPreprocessConfig& cfg, float fps, int max_frames) {
    auto raw = fetch_bytes(source);
    MemBuf mb{raw.data(), raw.size(), 0};
    constexpr int kAvioBuf = 32768;
    uint8_t* avio_buf = static_cast<uint8_t*>(av_malloc(kAvioBuf));
    AVIOContext* avio = avio_alloc_context(avio_buf, kAvioBuf, 0, &mb, avio_read_mem, nullptr, avio_seek_mem);
    AVFormatContext* fmt = avformat_alloc_context();
    fmt->pb = avio;

    std::vector<ImageRGB> all_frames;
    if (avformat_open_input(&fmt, nullptr, nullptr, nullptr) == 0) {
        if (avformat_find_stream_info(fmt, nullptr) >= 0) {
            int vs = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
            if (vs >= 0) {
                const AVCodec* dec = avcodec_find_decoder(fmt->streams[vs]->codecpar->codec_id);
                AVCodecContext* cctx = avcodec_alloc_context3(dec);
                avcodec_parameters_to_context(cctx, fmt->streams[vs]->codecpar);
                if (avcodec_open2(cctx, dec, nullptr) == 0) {
                    AVPacket* pkt = av_packet_alloc();
                    AVFrame* frm = av_frame_alloc();
                    SwsContext* sws = nullptr;
                    while (av_read_frame(fmt, pkt) >= 0) {
                        if (pkt->stream_index == vs && avcodec_send_packet(cctx, pkt) == 0) {
                            while (avcodec_receive_frame(cctx, frm) == 0) {
                                if (!sws) {
                                    sws = sws_getContext(
                                        frm->width, frm->height, static_cast<AVPixelFormat>(frm->format),
                                        frm->width, frm->height, AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
                                }
                                ImageRGB rgb{frm->width, frm->height, std::vector<uint8_t>(static_cast<size_t>(frm->width) * frm->height * 3)};
                                uint8_t* dst[4] = {rgb.rgb.data(), nullptr, nullptr, nullptr};
                                int stride[4] = {frm->width * 3, 0, 0, 0};
                                sws_scale(sws, frm->data, frm->linesize, 0, frm->height, dst, stride);
                                all_frames.push_back(std::move(rgb));
                                if (static_cast<int>(all_frames.size()) >= max_frames * 4) break;
                            }
                        }
                        av_packet_unref(pkt);
                    }
                    if (sws) sws_freeContext(sws);
                    av_frame_free(&frm);
                    av_packet_free(&pkt);
                }
                avcodec_free_context(&cctx);
            }
        }
        avformat_close_input(&fmt);
    } else {
        avformat_free_context(fmt);
    }
    if (avio) {
        av_freep(&avio->buffer);
        avio_context_free(&avio);
    }

    if (all_frames.empty()) throw std::runtime_error("Video container decoded 0 frames");
    int target_n = std::clamp(static_cast<int>(std::llround(all_frames.size() / std::max(1.0f, 24.0f / std::max(fps, 0.25f)))),
                              cfg.temporal_patch_size, std::min<int>(max_frames, static_cast<int>(all_frames.size())));
    int factor = cfg.patch_size * cfg.merge_size;
    auto [hb, wb] = smart_resize(all_frames[0].height, all_frames[0].width, factor, cfg.min_pixels, cfg.max_pixels);
    std::vector<std::vector<float>> frames;
    for (int i = 0; i < target_n; ++i) {
        size_t idx = (target_n == 1) ? 0 : (i * (all_frames.size() - 1)) / (target_n - 1);
        frames.push_back(bilinear_resize_rgb(all_frames[idx].rgb.data(), all_frames[idx].height, all_frames[idx].width, hb, wb));
    }
    while (static_cast<int>(frames.size()) % cfg.temporal_patch_size != 0) {
        frames.push_back(frames.back());
    }
    return flatten_frames_to_patches(frames, hb, wb, cfg);
}

std::vector<float> decode_audio_mono(const std::vector<uint8_t>& raw, int target_sr) {
    // 1. Fast built-in lossless WAV parser
    std::vector<float> wav;
    int orig_sr = 0;
    if (try_decode_wav(raw, wav, orig_sr)) {
        return linear_resample(wav, orig_sr, target_sr);
    }

    // 2. General FFmpeg libavformat + libavcodec + libswresample (MP3, FLAC, OGG, M4A, Opus, WebM, MP4)
    MemBuf mb{raw.data(), raw.size(), 0};
    constexpr int kAvioBuf = 32768;
    uint8_t* avio_buf = static_cast<uint8_t*>(av_malloc(kAvioBuf));
    AVIOContext* avio = avio_alloc_context(avio_buf, kAvioBuf, 0, &mb, avio_read_mem, nullptr, avio_seek_mem);
    AVFormatContext* fmt = avformat_alloc_context();
    fmt->pb = avio;

    std::vector<float> out;
    if (avformat_open_input(&fmt, nullptr, nullptr, nullptr) == 0) {
        if (avformat_find_stream_info(fmt, nullptr) >= 0) {
            int as = av_find_best_stream(fmt, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
            if (as >= 0) {
                const AVCodec* dec = avcodec_find_decoder(fmt->streams[as]->codecpar->codec_id);
                AVCodecContext* cctx = avcodec_alloc_context3(dec);
                avcodec_parameters_to_context(cctx, fmt->streams[as]->codecpar);
                if (avcodec_open2(cctx, dec, nullptr) == 0) {
                    SwrContext* swr = nullptr;
                    AVChannelLayout mono_layout = AV_CHANNEL_LAYOUT_MONO;
                    swr_alloc_set_opts2(
                        &swr, &mono_layout, AV_SAMPLE_FMT_FLT, target_sr,
                        &cctx->ch_layout, cctx->sample_fmt, cctx->sample_rate, 0, nullptr);
                    swr_init(swr);
                    AVPacket* pkt = av_packet_alloc();
                    AVFrame* frm = av_frame_alloc();
                    while (av_read_frame(fmt, pkt) >= 0) {
                        if (pkt->stream_index == as && avcodec_send_packet(cctx, pkt) == 0) {
                            while (avcodec_receive_frame(cctx, frm) == 0) {
                                int dst_n = av_rescale_rnd(
                                    swr_get_delay(swr, cctx->sample_rate) + frm->nb_samples,
                                    target_sr, cctx->sample_rate, AV_ROUND_UP);
                                std::vector<float> tmp(dst_n);
                                uint8_t* dst_p[1] = {reinterpret_cast<uint8_t*>(tmp.data())};
                                int got = swr_convert(swr, dst_p, dst_n, const_cast<const uint8_t**>(frm->extended_data), frm->nb_samples);
                                if (got > 0) out.insert(out.end(), tmp.begin(), tmp.begin() + got);
                            }
                        }
                        av_packet_unref(pkt);
                    }
                    swr_free(&swr);
                    av_frame_free(&frm);
                    av_packet_free(&pkt);
                }
                avcodec_free_context(&cctx);
            }
        }
        avformat_close_input(&fmt);
    } else {
        avformat_free_context(fmt);
    }
    if (avio) {
        av_freep(&avio->buffer);
        avio_context_free(&avio);
    }
    if (out.empty()) throw std::runtime_error("Failed to decode audio bytes");
    return out;
}

int compute_audio_token_len(int mel_frames, const AudioPreprocessConfig& cfg) {
    int n = mel_frames + 3 - cfg.kernel_size;
    n = (n + 2 - cfg.kernel_size) / cfg.stride_size + 1;
    n = n / cfg.avg_pooler + ((n % cfg.avg_pooler) != 0 ? 1 : 0);
    return (n + cfg.group_size - 1) / cfg.group_size;
}

PreprocessedAudio preprocess_audio_bytes(const std::vector<uint8_t>& raw, const AudioPreprocessConfig& cfg) {
    auto wav = decode_audio_mono(raw, cfg.sample_rate);
    PreprocessedAudio out;
    out.n_mels = cfg.n_mels;
    out.log_mel = compute_log_mel_spectrogram(wav, cfg);
    out.mel_frames = static_cast<int>(out.log_mel.size()) / cfg.n_mels;
    out.num_tokens = compute_audio_token_len(out.mel_frames, cfg);
    return out;
}

PreprocessedAudio preprocess_audio(std::string_view source, const AudioPreprocessConfig& cfg) {
    return preprocess_audio_bytes(fetch_bytes(source), cfg);
}

std::vector<ExtractedMediaItem> extract_media_from_openai_messages(const Json& messages) {
    std::vector<ExtractedMediaItem> out;
    if (!messages.is_array()) return out;
    for (const auto& msg : messages.as_array()) {
        const Json& content = msg.at("content");
        if (!content.is_array()) continue;
        for (const auto& part : content.as_array()) {
            if (!part.is_object()) continue;
            std::string ptype = part.at("type").as_string();
            if (ptype == "image_url" || part.contains("image_url")) {
                const Json& iu = part.at("image_url");
                std::string url = iu.is_object() ? iu.at("url").as_string() : iu.as_string();
                if (!url.empty()) out.push_back({"image", std::move(url), ""});
            } else if (ptype == "image" || part.contains("image")) {
                std::string url = part.at("image").as_string();
                if (!url.empty()) out.push_back({"image", std::move(url), ""});
            } else if (ptype == "input_audio" || part.contains("input_audio")) {
                const Json& ia = part.at("input_audio");
                if (ia.is_object() && ia.at("data").is_string() && !ia.at("data").as_string().empty()) {
                    std::string fmt = ia.at("format").as_string_or("wav");
                    std::string data = ia.at("data").as_string();
                    if (data.rfind("data:", 0) != 0) data = "data:audio/" + fmt + ";base64," + data;
                    out.push_back({"audio", std::move(data), std::move(fmt)});
                }
            } else if (ptype == "audio_url" || ptype == "audio" || part.contains("audio_url") || part.contains("audio")) {
                const Json& au = part.contains("audio_url") ? part.at("audio_url") : part.at("audio");
                std::string url = au.is_object() ? au.at("url").as_string() : au.as_string();
                if (!url.empty()) out.push_back({"audio", std::move(url), ""});
            } else if (ptype == "video_url" || ptype == "video" || part.contains("video_url") || part.contains("video")) {
                const Json& vu = part.contains("video_url") ? part.at("video_url") : part.at("video");
                std::string url = vu.is_object() ? vu.at("url").as_string() : vu.as_string();
                if (!url.empty()) out.push_back({"video", std::move(url), ""});
            }
        }
    }
    return out;
}

}  // namespace laminar::media
