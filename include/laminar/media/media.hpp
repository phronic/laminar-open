// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laminar/core/json.hpp"
#include "laminar/core/types.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace laminar::media {

struct ImageRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // H * W * 3 interleaved RGB
};

struct ExtractedMediaItem {
    std::string kind;    // "image" | "video" | "audio"
    std::string source;  // URL, data URI, or file path
    std::string format;  // optional format hint (e.g. "wav", "mp3")
};

struct VisualPreprocessConfig {
    int patch_size = 16;
    int merge_size = 2;
    int temporal_patch_size = 2;
    int min_pixels = 8192;
    int max_pixels = 2097152;
};

struct AudioPreprocessConfig {
    int sample_rate = 24000;
    int n_fft = 960;
    int hop_length = 240;
    int win_length = 960;
    int n_mels = 128;
    float f_min = 0.0f;
    float f_max = 12000.0f;
    int kernel_size = 3;
    int stride_size = 2;
    int avg_pooler = 2;
    int group_size = 4;
};

/// Base64 decode (tolerates whitespace/newlines).
std::vector<uint8_t> base64_decode(std::string_view input);

/// Base64 encode.
std::string base64_encode(const uint8_t* data, size_t len);

/// Fetch raw bytes from data URI, file://, local path, or http(s):// URL.
std::vector<uint8_t> fetch_bytes(std::string_view source);

/// Decode PNG, JPEG, or FFmpeg-supported image bytes into RGB24.
ImageRGB decode_image_bytes(const std::vector<uint8_t>& raw);

/// Aspect-preserving smart resize matching MiMo-VL / Qwen2-VL.
std::pair<int, int> smart_resize(int height, int width, int factor, int min_pixels, int max_pixels);

/// Preprocess an image (PNG/JPEG/data-URI/URL/path) into CLIP-normalized MiMo-VL flat patches.
PreprocessedVisual preprocess_image(std::string_view source, const VisualPreprocessConfig& cfg);

/// Preprocess a video (MP4/WebM/MKV via libavformat/libavcodec/libswscale) into flat patches.
PreprocessedVisual preprocess_video(
    std::string_view source, const VisualPreprocessConfig& cfg, float fps = 1.0f, int max_frames = 32);

/// Decode WAV (built-in) or MP3/FLAC/OGG/M4A/MP4 audio (libavformat/libavcodec/libswresample) to mono float32 at `target_sr`.
std::vector<float> decode_audio_mono(const std::vector<uint8_t>& raw, int target_sr = 24000);

/// Compute log-mel spectrogram `[T_mel, n_mels]` + exact MiMo audio token count from raw audio bytes or source string.
PreprocessedAudio preprocess_audio(std::string_view source, const AudioPreprocessConfig& cfg);
PreprocessedAudio preprocess_audio_bytes(const std::vector<uint8_t>& raw, const AudioPreprocessConfig& cfg);

/// Compute MiMo audio token count from mel frame count.
int compute_audio_token_len(int mel_frames, const AudioPreprocessConfig& cfg);

/// Extract ordered image/audio/video parts from OpenAI `messages` array.
std::vector<ExtractedMediaItem> extract_media_from_openai_messages(const Json& messages);

}  // namespace laminar::media
