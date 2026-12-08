#include "src/models/qwen3_tts/hip/synthesis_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/qwen3_tts/audio.hpp"
#include "src/models/qwen3_tts/hip/speaker_encoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/speech_decoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/speech_encoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/talker_runtime.hpp"
#include "src/models/qwen3_tts/npu/speaker_encoder_npu.hpp"
#include "src/models/qwen3_tts/npu/speech_decoder_npu.hpp"
#include "src/models/qwen3_tts/npu/speech_encoder_npu.hpp"
#include "src/models/qwen3_tts/npu/talker_npu.hpp"
#include "src/models/qwen3_tts/speaker_blend.hpp"
#include "src/models/qwen3_tts/tokenizer.hpp"

namespace gufo::models::qwen3_tts::hip {
namespace {

void SetError(std::string* error, std::string_view message) {
  if (error != nullptr) {
    error->assign(message);
  }
}

bool SameAudio(const AudioBuffer& left, const AudioBuffer& right) {
  return left.sample_rate == right.sample_rate &&
         left.channels == right.channels && left.samples == right.samples;
}

/// Progressive streaming chunk schedule (2 -> 2 -> 4 -> 6 -> 10 -> 16 frames).
///
/// Emitting the first chunk at 2 frames (160 ms of 24 kHz audio) cuts first-
/// audio latency sharply compared to waiting for 4 frames, while ramping the
/// chunk size gradually keeps every chunk's talker + waveform-decoder time
/// inside the accumulated real-time playout buffer (eliminating the ~245 ms
/// chunk-1 -> chunk-2 stall of jumping straight from 4 to 16 frames) before
/// settling at 16-frame steady-state decoder efficiency.
std::size_t NextStreamChunkFrames(std::size_t emitted_frames) noexcept {
  if (emitted_frames < 4) {
    return 2;
  }
  if (emitted_frames < 8) {
    return 4;
  }
  if (emitted_frames < 14) {
    return 6;
  }
  if (emitted_frames < 24) {
    return 10;
  }
  return 16;
}

struct PromptTokens {
  std::vector<std::uint32_t> input;
  std::vector<std::uint32_t> instruction;
};

struct NativePrompt {
  TalkerPromptOutput talker;
  SpeechEncoderOutput reference_codes;
  bool prepend_reference_audio{false};
};

struct BaseAudioFeatures {
  AudioBuffer audio;
  SpeakerEncoderOutput speaker;
  std::unique_ptr<SpeechEncoderOutput> speech;
};

bool IsAsciiWhitespace(char ch) noexcept {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

/// Incrementally tokenizes streamed UTF-8 text chunks while preserving exact
/// Qwen2 byte-level BPE parity with whole-string tokenization by flushing up
/// to the start of the last whitespace-prefixed word (keeping leading spaces
/// attached to the following word).
class IncrementalTextTokenizer {
public:
  IncrementalTextTokenizer(const Tokenizer& tokenizer,
                           const std::function<bool(std::string*)>& next_text,
                           std::string initial_text)
      : tokenizer_(tokenizer),
        next_text_(next_text),
        pending_(std::move(initial_text)) {}

  [[nodiscard]] bool PullTokens(std::vector<std::uint32_t>* out,
                                bool* reached_eof, std::string* error) {
    out->clear();
    while (out->empty()) {
      std::size_t cut = std::string::npos;
      for (std::size_t i = pending_.size(); i > 1; --i) {
        if (IsAsciiWhitespace(pending_[i - 1]) &&
            !IsAsciiWhitespace(pending_[i - 2])) {
          cut = i - 1;
          break;
        }
      }
      if (cut != std::string::npos && cut > 0) {
        const std::string piece = pending_.substr(0, cut);
        pending_.erase(0, cut);
        if (!tokenizer_.Encode(piece, out, error)) {
          return false;
        }
        if (!out->empty()) {
          *reached_eof = false;
          return true;
        }
      }
      if (eof_) {
        if (!pending_.empty()) {
          const std::string rest = std::move(pending_);
          pending_.clear();
          if (!tokenizer_.Encode(rest, out, error)) {
            return false;
          }
        }
        *reached_eof = true;
        return true;
      }
      std::string delta;
      if (!next_text_(&delta)) {
        SetError(error, "Qwen3-TTS dual-track text stream cancelled");
        return false;
      }
      if (delta.empty()) {
        eof_ = true;
      } else {
        pending_.append(delta);
      }
    }
    *reached_eof = eof_;
    return true;
  }

  [[nodiscard]] bool eof() const noexcept { return eof_; }

private:
  const Tokenizer& tokenizer_;
  const std::function<bool(std::string*)>& next_text_;
  std::string pending_;
  bool eof_{false};
};

}  // namespace

struct SynthesisHipRuntime::Impl {
  using PromptBuilder = bool (Impl::*)(const SynthesisRequest&,
                                       const PromptTokens&, NativePrompt*,
                                       std::string*);

  [[nodiscard]] static std::unique_ptr<Impl> Create(
      const std::string& model_root, std::size_t maximum_context_tokens,
      ModelVariant variant, std::string* error, SynthesisDevice device,
      TalkerQuantMode quant) {
    auto impl =
        std::unique_ptr<Impl>(new Impl(maximum_context_tokens, variant));
    impl->device_ = device;
    impl->quant_ = quant;
    if (!impl->Initialize(model_root, error)) {
      return nullptr;
    }
    return impl;
  }

  [[nodiscard]] bool Generate(const SynthesisRequest& request,
                              const CancellationCheck& is_cancelled,
                              SynthesisResult* result, std::string* error) {
    if (!PrepareResult(result, error) || IsCancelled(is_cancelled, error)) {
      return false;
    }

    if (request.next_text) {
      return GenerateDualTrack(request, is_cancelled, result, error);
    }

    PromptTokens tokens;
    if (!Tokenize(request, &tokens, error)) {
      return false;
    }

    NativePrompt prompt;
    if (!(this->*prompt_builder_)(request, tokens, &prompt, error) ||
        !FitsContext(prompt.talker, request.max_new_tokens, error)) {
      return false;
    }

    if (request.on_audio) {
      return GenerateStreaming(request, prompt, is_cancelled, result, error);
    }
    if (device_ == SynthesisDevice::kNpu) {
      return GenerateOverlapped(request, prompt, is_cancelled, result, error);
    }
    TalkerGenerationOutput generated;
    if (!GenerateCodecFrames(request, prompt.talker, is_cancelled, &generated,
                             error) ||
        IsCancelled(is_cancelled, error)) {
      return false;
    }
    return Decode(prompt, generated, result, error);
  }

private:
  [[nodiscard]] bool GenerateDualTrack(const SynthesisRequest& request,
                                       const CancellationCheck& is_cancelled,
                                       SynthesisResult* result,
                                       std::string* error) {
    PromptTokens tokens;
    if (!tokenizer_.EncodeAssistantPrompt("", &tokens.input, error)) {
      return false;
    }
    if (tokens.input.size() < 8) {
      SetError(error, "Qwen3-TTS empty assistant prompt template is too short");
      return false;
    }
    if (!request.instruct.empty() &&
        !tokenizer_.EncodeInstructionPrompt(request.instruct,
                                            &tokens.instruction, error)) {
      return false;
    }

    const auto wrap_assistant = [&](std::span<const std::uint32_t> text_ids)
        -> std::vector<std::uint32_t> {
      std::vector<std::uint32_t> wrapped;
      wrapped.reserve(tokens.input.size() + text_ids.size());
      wrapped.insert(wrapped.end(), tokens.input.begin(),
                     tokens.input.begin() + 3);
      wrapped.insert(wrapped.end(), text_ids.begin(), text_ids.end());
      wrapped.insert(wrapped.end(), tokens.input.end() - 5, tokens.input.end());
      return wrapped;
    };

    IncrementalTextTokenizer text_stream(tokenizer_, request.next_text,
                                         request.text);
    std::vector<std::uint32_t> initial_ids;
    bool stream_eof = false;

    NativePrompt prompt;
    if (variant_ == ModelVariant::kBase) {
      BaseAudioFeatures* features =
          PrepareBaseAudio(request.reference_audio, error);
      if (features == nullptr) {
        return false;
      }
      std::vector<std::uint32_t> reference_ids;
      std::size_t min_initial = 1;
      if (!request.speaker_embedding_only) {
        if (!PrepareBaseReference(request, *features, &reference_ids,
                                  &prompt.reference_codes, error)) {
          return false;
        }
        const std::size_t ref_text_tokens =
            reference_ids.size() >= 5 ? reference_ids.size() - 5 : 0;
        const std::size_t ref_codec_rows = prompt.reference_codes.frames + 1;
        min_initial = ref_codec_rows > ref_text_tokens
                          ? ref_codec_rows - ref_text_tokens
                          : 1;
      }
      while (initial_ids.size() < min_initial && !stream_eof) {
        if (IsCancelled(is_cancelled, error)) {
          return false;
        }
        std::vector<std::uint32_t> chunk_ids;
        if (!text_stream.PullTokens(&chunk_ids, &stream_eof, error)) {
          return false;
        }
        initial_ids.insert(initial_ids.end(), chunk_ids.begin(),
                           chunk_ids.end());
      }
      if (initial_ids.empty()) {
        SetError(error, "Qwen3-TTS dual-track text stream produced no tokens");
        return false;
      }
      const std::vector<std::uint32_t> assistant_ids =
          wrap_assistant(initial_ids);
      std::vector<float> blended_speaker;
      std::span<const float> speaker_embedding = features->speaker.embedding;
      if (!request.blend_references.empty()) {
        std::vector<std::vector<float>> component_embeddings;
        component_embeddings.reserve(1 + request.blend_references.size());
        component_embeddings.push_back(features->speaker.embedding);
        std::vector<float> component_weights;
        component_weights.reserve(1 + request.blend_references.size());
        component_weights.push_back(request.reference_audio_weight);
        for (const auto& blend_ref : request.blend_references) {
          BaseAudioFeatures* secondary =
              PrepareBaseAudio(blend_ref.reference_audio, error);
          if (secondary == nullptr) {
            return false;
          }
          component_embeddings.push_back(secondary->speaker.embedding);
          component_weights.push_back(blend_ref.weight);
        }
        std::vector<WeightedSpeakerEmbedding> weighted;
        weighted.reserve(component_embeddings.size());
        for (std::size_t i = 0; i < component_embeddings.size(); ++i) {
          weighted.push_back({
              .embedding = component_embeddings[i],
              .weight = component_weights[i],
          });
        }
        if (!BlendSpeakerEmbeddings(weighted, &blended_speaker, error)) {
          return false;
        }
        speaker_embedding = blended_speaker;
      }
      prompt.prepend_reference_audio = !request.speaker_embedding_only;
      if (!talker_->BuildVoiceClonePrompt(
              {
                  .input_ids = assistant_ids,
                  .reference_ids = reference_ids,
                  .reference_codes = prompt.reference_codes.codes,
                  .speaker_embedding = speaker_embedding,
                  .reference_frames = prompt.reference_codes.frames,
                  .language = request.language,
                  .icl_mode = !request.speaker_embedding_only,
                  .dual_track = request.speaker_embedding_only,
                  .end_of_text = stream_eof,
              },
              &prompt.talker, error)) {
        return false;
      }
    } else {
      while (initial_ids.empty() && !stream_eof) {
        if (IsCancelled(is_cancelled, error)) {
          return false;
        }
        std::vector<std::uint32_t> chunk_ids;
        if (!text_stream.PullTokens(&chunk_ids, &stream_eof, error)) {
          return false;
        }
        initial_ids.insert(initial_ids.end(), chunk_ids.begin(),
                           chunk_ids.end());
      }
      if (initial_ids.empty()) {
        SetError(error, "Qwen3-TTS dual-track text stream produced no tokens");
        return false;
      }
      const std::vector<std::uint32_t> assistant_ids =
          wrap_assistant(initial_ids);
      if (variant_ == ModelVariant::kCustomVoice) {
        if (!talker_->BuildCustomVoicePrompt(
                assistant_ids, tokens.instruction, request.speaker,
                request.language, &prompt.talker, error,
                /*dual_track=*/true, /*end_of_text=*/stream_eof)) {
          return false;
        }
      } else if (variant_ == ModelVariant::kVoiceDesign) {
        if (request.instruct.empty()) {
          SetError(error,
                   "Qwen3-TTS VoiceDesign requires a non-empty instruction");
          return false;
        }
        if (!talker_->BuildVoiceDesignPrompt(
                assistant_ids, tokens.instruction, request.language,
                &prompt.talker, error,
                /*dual_track=*/true, /*end_of_text=*/stream_eof)) {
          return false;
        }
      } else {
        SetError(error, "unsupported Qwen3-TTS variant");
        return false;
      }
    }

    if (!FitsContext(prompt.talker, request.max_new_tokens, error)) {
      return false;
    }

    const std::size_t hidden = prompt.talker.tts_pad.size();
    std::deque<std::vector<float>> pending_rows;
    const std::size_t seeded_rows = prompt.talker.trailing_text.size() / hidden;
    for (std::size_t r = 0; r < seeded_rows; ++r) {
      const float* row_ptr = prompt.talker.trailing_text.data() + (r * hidden);
      pending_rows.emplace_back(row_ptr, row_ptr + hidden);
    }
    bool eos_emitted = stream_eof;

    const NextTextEmbedding next_text_embedding =
        [&](std::vector<float>* row, std::string* feed_error) -> bool {
      while (pending_rows.empty() && !eos_emitted) {
        if (IsCancelled(is_cancelled, feed_error)) {
          return false;
        }
        std::vector<std::uint32_t> more_ids;
        bool reached_eof = false;
        if (!text_stream.PullTokens(&more_ids, &reached_eof, feed_error)) {
          return false;
        }
        if (!more_ids.empty()) {
          std::vector<float> projected;
          if (!talker_->ProjectTextTokens(more_ids, &projected, feed_error)) {
            return false;
          }
          const std::size_t count = projected.size() / hidden;
          for (std::size_t i = 0; i < count; ++i) {
            const float* ptr = projected.data() + (i * hidden);
            pending_rows.emplace_back(ptr, ptr + hidden);
          }
        }
        if (reached_eof) {
          pending_rows.push_back(prompt.talker.tts_eos);
          eos_emitted = true;
        }
      }
      if (!pending_rows.empty()) {
        *row = std::move(pending_rows.front());
        pending_rows.pop_front();
        return true;
      }
      *row = prompt.talker.tts_pad;
      return true;
    };

    if (request.on_audio) {
      return GenerateStreaming(request, prompt, is_cancelled, result, error,
                               next_text_embedding);
    }
    TalkerGenerationOutput generated;
    if (!GenerateCodecFrames(request, prompt.talker, is_cancelled, &generated,
                             error, next_text_embedding) ||
        IsCancelled(is_cancelled, error)) {
      return false;
    }
    return Decode(prompt, generated, result, error);
  }

  [[nodiscard]] bool GenerateStreaming(
      const SynthesisRequest& request, const NativePrompt& prompt,
      const CancellationCheck& is_cancelled, SynthesisResult* result,
      std::string* error, const NextTextEmbedding& next_text = {}) {
    const std::size_t reference_frames =
        prompt.prepend_reference_audio ? prompt.reference_codes.frames : 0;
    if (device_ == SynthesisDevice::kNpu) {
      std::vector<std::uint32_t> codes;
      if (reference_frames != 0)
        codes = prompt.reference_codes.codes;
      std::size_t decoded_frames = 0;
      std::size_t emitted_frames = 0;
      std::string stream_error;
      const auto emit = [&](const TalkerGenerationOutput& generated,
                            bool flush) {
        const std::size_t pending = generated.frames - emitted_frames;
        if (pending == 0 ||
            (!flush && pending < NextStreamChunkFrames(emitted_frames)))
          return true;
        if (IsCancelled(is_cancelled, &stream_error))
          return false;
        codes.resize(reference_frames * 16);
        codes.insert(codes.end(), generated.codes.begin(),
                     generated.codes.end());
        SpeechDecoderOutput audio;
        const bool first_reference =
            decoded_frames == 0 && reference_frames != 0;
        if (!(first_reference ? decoder_->DecodeAfterReference(
                                    codes, reference_frames + generated.frames,
                                    reference_frames, &audio, &stream_error)
                              : decoder_->DecodeIncremental(
                                    codes, reference_frames + generated.frames,
                                    decoded_frames, &audio, &stream_error)))
          return false;
        decoded_frames = reference_frames + generated.frames;
        emitted_frames = generated.frames;
        const auto samples = std::span<const float>(audio.samples);
        if (!request.on_audio(samples)) {
          stream_error = "Qwen3-TTS audio stream cancelled";
          return false;
        }
        result->sample_count += samples.size();
        return true;
      };
      TalkerGenerationOutput generated;
      if (!talker_->Generate(
              prompt.talker, request.max_new_tokens, request.sampling,
              is_cancelled, &generated, error,
              [&](const auto& progress) { return emit(progress, false); },
              next_text) ||
          !emit(generated, true) || generated.frames == 0) {
        if (!stream_error.empty())
          SetError(error, stream_error);
        *result = {};
        return false;
      }
      result->sample_rate = 24000;
      result->code_groups = static_cast<std::uint32_t>(generated.code_groups);
      result->codes.assign(generated.codes.begin(), generated.codes.end());
      return true;
    }

    // Overlap incremental SpeechDecoder execution and audio delivery on a
    // dedicated worker thread (and its own HIP stream) so talker generation
    // continues immediately while the previous chunk decodes and streams out.
    struct DecodeJob {
      std::vector<std::uint32_t> codes;
      std::size_t generated_frames{0};
    };
    std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<DecodeJob> queue;
    bool producer_done = false;
    std::atomic<bool> stream_failed{false};
    std::string stream_error;
    std::size_t streamed_samples = 0;
    std::size_t completed_chunks = 0;

    std::thread decoder_worker([&] {
      std::size_t decoded_frames = 0;
      while (true) {
        DecodeJob job;
        {
          std::unique_lock<std::mutex> lock(queue_mutex);
          queue_cv.wait(lock, [&] {
            return !queue.empty() || producer_done ||
                   stream_failed.load(std::memory_order_acquire);
          });
          if (stream_failed.load(std::memory_order_acquire))
            return;
          if (queue.empty()) {
            if (producer_done)
              return;
            continue;
          }
          job = std::move(queue.front());
          queue.pop_front();
        }
        std::string worker_error;
        if (IsCancelled(is_cancelled, &worker_error)) {
          std::lock_guard<std::mutex> lock(queue_mutex);
          if (stream_error.empty())
            stream_error = std::move(worker_error);
          stream_failed.store(true, std::memory_order_release);
          queue_cv.notify_all();
          return;
        }
        SpeechDecoderOutput audio;
        const bool first_reference =
            decoded_frames == 0 && reference_frames != 0;
        const std::size_t total_frames =
            reference_frames + job.generated_frames;
        if (!(first_reference ? decoder_->DecodeAfterReference(
                                    job.codes, total_frames, reference_frames,
                                    &audio, &worker_error)
                              : decoder_->DecodeIncremental(
                                    job.codes, total_frames, decoded_frames,
                                    &audio, &worker_error))) {
          std::lock_guard<std::mutex> lock(queue_mutex);
          if (stream_error.empty())
            stream_error = std::move(worker_error);
          stream_failed.store(true, std::memory_order_release);
          queue_cv.notify_all();
          return;
        }
        decoded_frames = total_frames;
        const auto samples = std::span<const float>(audio.samples);
        if (!request.on_audio(samples)) {
          std::lock_guard<std::mutex> lock(queue_mutex);
          if (stream_error.empty())
            stream_error = "Qwen3-TTS audio stream cancelled";
          stream_failed.store(true, std::memory_order_release);
          queue_cv.notify_all();
          return;
        }
        streamed_samples += samples.size();
        {
          std::lock_guard<std::mutex> lock(queue_mutex);
          ++completed_chunks;
        }
        queue_cv.notify_all();
      }
    });

    const auto stop_worker = [&] {
      {
        std::lock_guard<std::mutex> lock(queue_mutex);
        producer_done = true;
      }
      queue_cv.notify_all();
      if (decoder_worker.joinable())
        decoder_worker.join();
    };
    struct WorkerGuard {
      decltype(stop_worker)& stop;
      ~WorkerGuard() { stop(); }
    } guard{stop_worker};

    std::size_t emitted_frames = 0;
    const auto enqueue_chunk = [&](const TalkerGenerationOutput& generated,
                                   bool flush) {
      if (stream_failed.load(std::memory_order_acquire))
        return false;
      const std::size_t pending = generated.frames - emitted_frames;
      if (pending == 0 ||
          (!flush && pending < NextStreamChunkFrames(emitted_frames)))
        return true;
      std::string cancel_error;
      if (IsCancelled(is_cancelled, &cancel_error)) {
        std::lock_guard<std::mutex> lock(queue_mutex);
        if (stream_error.empty())
          stream_error = std::move(cancel_error);
        stream_failed.store(true, std::memory_order_release);
        return false;
      }
      DecodeJob job;
      job.generated_frames = generated.frames;
      job.codes.reserve((reference_frames + generated.frames) * 16);
      if (reference_frames != 0)
        job.codes.assign(prompt.reference_codes.codes.begin(),
                         prompt.reference_codes.codes.end());
      job.codes.insert(job.codes.end(), generated.codes.begin(),
                       generated.codes.end());
      const bool wait_first = (emitted_frames == 0);
      emitted_frames = generated.frames;
      {
        std::unique_lock<std::mutex> lock(queue_mutex);
        queue.push_back(std::move(job));
        queue_cv.notify_one();
        // Let the tiny 2-frame first chunk decode uncontested for minimal TTFA
        // before overlapping talker frames with subsequent larger chunks.
        if (wait_first) {
          queue_cv.wait(lock, [&] {
            return completed_chunks >= 1 ||
                   stream_failed.load(std::memory_order_acquire);
          });
        }
      }
      return !stream_failed.load(std::memory_order_acquire);
    };

    const CancellationCheck combined_cancel = [&] {
      return stream_failed.load(std::memory_order_acquire) ||
             (is_cancelled && is_cancelled());
    };
    TalkerGenerationOutput generated;
    const bool talker_ok =
        talker_->Generate(
            prompt.talker, request.max_new_tokens, request.sampling,
            combined_cancel, &generated, error,
            [&](const auto& progress) {
              return enqueue_chunk(progress, false);
            },
            next_text) &&
        enqueue_chunk(generated, true) && generated.frames != 0;
    stop_worker();

    if (!talker_ok || stream_failed.load(std::memory_order_acquire)) {
      if (!stream_error.empty())
        SetError(error, stream_error);
      *result = {};
      return false;
    }
    result->sample_rate = 24000;
    result->sample_count = streamed_samples;
    result->code_groups = static_cast<std::uint32_t>(generated.code_groups);
    result->codes.assign(generated.codes.begin(), generated.codes.end());
    return true;
  }

  /// Buffered synthesis on the NPU: each 16-frame chunk decodes as soon as
  /// it is generated, between frames. Every model step runs on the NPU, and
  /// the talker/predictor program and the decoder's are separate hardware
  /// contexts, so decoding in between (rather than on a concurrent thread)
  /// costs one context switch each way per chunk instead of one per frame.
  /// The incremental decoder keeps every convolution and attention history, so
  /// the samples equal those of one Decode after generation.
  [[nodiscard]] bool GenerateOverlapped(const SynthesisRequest& request,
                                        const NativePrompt& prompt,
                                        const CancellationCheck& is_cancelled,
                                        SynthesisResult* result,
                                        std::string* error) {
    const std::size_t reference_frames =
        prompt.prepend_reference_audio ? prompt.reference_codes.frames : 0;
    bool failed = false;
    std::string decode_error;
    std::vector<float> samples;
    std::size_t decoded = 0, emitted = 0;
    const auto emit = [&](const TalkerGenerationOutput& generated, bool flush) {
      const std::size_t pending = generated.frames - emitted;
      if (failed || pending == 0 || (!flush && pending < 16))
        return !failed;
      std::vector<std::uint32_t> codes;
      if (reference_frames != 0)
        codes = prompt.reference_codes.codes;
      codes.resize(reference_frames * 16);
      codes.insert(codes.end(), generated.codes.begin(), generated.codes.end());
      const std::size_t frames = reference_frames + generated.frames;
      SpeechDecoderOutput audio;
      const bool first_reference = decoded == 0 && reference_frames != 0;
      if (!(first_reference
                ? decoder_->DecodeAfterReference(
                      codes, frames, reference_frames, &audio, &decode_error)
                : decoder_->DecodeIncremental(codes, frames, decoded, &audio,
                                              &decode_error))) {
        failed = true;
        return false;
      }
      decoded = frames;
      emitted = generated.frames;
      samples.insert(samples.end(), audio.samples.begin(), audio.samples.end());
      return true;
    };
    TalkerGenerationOutput generated;
    const bool generated_ok =
        talker_->Generate(
            prompt.talker, request.max_new_tokens, request.sampling,
            is_cancelled, &generated, error,
            [&](const auto& progress) { return emit(progress, false); }) &&
        emit(generated, true) && generated.frames != 0;
    if (!generated_ok || failed) {
      if (!decode_error.empty())
        SetError(error, decode_error);
      *result = {};
      return false;
    }
    SpeechDecoderOutput audio;
    audio.samples = std::move(samples);
    audio.sample_rate = 24000;
    PopulateResult(generated, std::move(audio), result);
    return true;
  }

  Impl(std::size_t maximum_context_tokens, ModelVariant variant)
      : maximum_context_tokens_(maximum_context_tokens), variant_(variant) {}

  [[nodiscard]] bool Initialize(const std::string& model_root,
                                std::string* error) {
    if (maximum_context_tokens_ == 0) {
      SetError(error, "Qwen3-TTS native context capacity must be positive");
      return false;
    }
    if (!SelectPromptBuilder(error) ||
        !Tokenizer::Load(model_root, &tokenizer_, error)) {
      return false;
    }
    if (device_ == SynthesisDevice::kNpu) {
      talker_ = npu::TalkerNpuRuntime::Create(model_root,
                                              maximum_context_tokens_, error);
    } else {
      talker_ = TalkerHipRuntime::Create(model_root, maximum_context_tokens_,
                                         error, quant_);
    }
    if (talker_ == nullptr) {
      return false;
    }
    if (device_ == SynthesisDevice::kNpu) {
      decoder_ = npu::SpeechDecoderNpuRuntime::Create(model_root, error);
    } else {
      const auto decoder_precision = quant_ == TalkerQuantMode::kBf16
                                         ? SpeechDecoderPrecision::kF32
                                         : SpeechDecoderPrecision::kF16Wmma;
      decoder_ =
          SpeechDecoderHipRuntime::Create(model_root, error, decoder_precision);
    }
    if (decoder_ == nullptr) {
      return false;
    }
    return variant_ != ModelVariant::kBase ||
           InitializeBaseEncoders(model_root, error);
  }

  [[nodiscard]] bool SelectPromptBuilder(std::string* error) {
    switch (variant_) {
      case ModelVariant::kCustomVoice:
        prompt_builder_ = &Impl::BuildCustomVoicePrompt;
        return true;
      case ModelVariant::kVoiceDesign:
        prompt_builder_ = &Impl::BuildVoiceDesignPrompt;
        return true;
      case ModelVariant::kBase:
        prompt_builder_ = &Impl::BuildBasePrompt;
        return true;
      case ModelVariant::kUnsupported:
        SetError(error, "unsupported Qwen3-TTS variant");
        return false;
    }
    SetError(error, "unsupported Qwen3-TTS variant");
    return false;
  }

  [[nodiscard]] bool InitializeBaseEncoders(const std::string& model_root,
                                            std::string* error) {
    if (device_ == SynthesisDevice::kNpu)
      speech_encoder_ = npu::SpeechEncoderNpuRuntime::Create(model_root, error);
    else
      speech_encoder_ = SpeechEncoderHipRuntime::Create(model_root, error);
    if (speech_encoder_ == nullptr) {
      return false;
    }
    if (device_ == SynthesisDevice::kNpu)
      speaker_encoder_ =
          npu::SpeakerEncoderNpuRuntime::Create(model_root, error);
    else
      speaker_encoder_ = SpeakerEncoderHipRuntime::Create(model_root, error);
    return speaker_encoder_ != nullptr;
  }

  [[nodiscard]] static bool PrepareResult(SynthesisResult* result,
                                          std::string* error) {
    if (result == nullptr) {
      SetError(error, "Qwen3-TTS native result must not be null");
      return false;
    }
    *result = {};
    return true;
  }

  [[nodiscard]] static bool IsCancelled(const CancellationCheck& is_cancelled,
                                        std::string* error) {
    if (!is_cancelled || !is_cancelled()) {
      return false;
    }
    SetError(error, "Qwen3-TTS native generation cancelled");
    return true;
  }

  [[nodiscard]] bool Tokenize(const SynthesisRequest& request,
                              PromptTokens* tokens, std::string* error) const {
    if (!tokenizer_.EncodeAssistantPrompt(request.text, &tokens->input,
                                          error)) {
      return false;
    }
    return request.instruct.empty() ||
           tokenizer_.EncodeInstructionPrompt(request.instruct,
                                              &tokens->instruction, error);
  }

  [[nodiscard]] bool BuildCustomVoicePrompt(const SynthesisRequest& request,
                                            const PromptTokens& tokens,
                                            NativePrompt* prompt,
                                            std::string* error) {
    return talker_->BuildCustomVoicePrompt(tokens.input, tokens.instruction,
                                           request.speaker, request.language,
                                           &prompt->talker, error);
  }

  [[nodiscard]] bool BuildVoiceDesignPrompt(const SynthesisRequest& request,
                                            const PromptTokens& tokens,
                                            NativePrompt* prompt,
                                            std::string* error) {
    if (request.instruct.empty()) {
      SetError(error, "Qwen3-TTS VoiceDesign requires a non-empty instruction");
      return false;
    }
    return talker_->BuildVoiceDesignPrompt(tokens.input, tokens.instruction,
                                           request.language, &prompt->talker,
                                           error);
  }

  [[nodiscard]] bool BuildBasePrompt(const SynthesisRequest& request,
                                     const PromptTokens& tokens,
                                     NativePrompt* prompt, std::string* error) {
    BaseAudioFeatures* features =
        PrepareBaseAudio(request.reference_audio, error);
    if (features == nullptr) {
      return false;
    }

    std::vector<std::uint32_t> reference_ids;
    if (!request.speaker_embedding_only &&
        !PrepareBaseReference(request, *features, &reference_ids,
                              &prompt->reference_codes, error)) {
      return false;
    }

    std::vector<float> blended_speaker;
    std::span<const float> speaker_embedding = features->speaker.embedding;
    if (!request.blend_references.empty()) {
      std::vector<std::vector<float>> component_embeddings;
      component_embeddings.reserve(1 + request.blend_references.size());
      component_embeddings.push_back(features->speaker.embedding);
      std::vector<float> component_weights;
      component_weights.reserve(1 + request.blend_references.size());
      component_weights.push_back(request.reference_audio_weight);
      for (const auto& blend_ref : request.blend_references) {
        BaseAudioFeatures* secondary =
            PrepareBaseAudio(blend_ref.reference_audio, error);
        if (secondary == nullptr) {
          return false;
        }
        component_embeddings.push_back(secondary->speaker.embedding);
        component_weights.push_back(blend_ref.weight);
      }
      std::vector<WeightedSpeakerEmbedding> weighted;
      weighted.reserve(component_embeddings.size());
      for (std::size_t i = 0; i < component_embeddings.size(); ++i) {
        weighted.push_back({
            .embedding = component_embeddings[i],
            .weight = component_weights[i],
        });
      }
      if (!BlendSpeakerEmbeddings(weighted, &blended_speaker, error)) {
        return false;
      }
      speaker_embedding = blended_speaker;
    }

    prompt->prepend_reference_audio = !request.speaker_embedding_only;
    return talker_->BuildVoiceClonePrompt(
        {
            .input_ids = tokens.input,
            .reference_ids = reference_ids,
            .reference_codes = prompt->reference_codes.codes,
            .speaker_embedding = speaker_embedding,
            .reference_frames = prompt->reference_codes.frames,
            .language = request.language,
            .icl_mode = !request.speaker_embedding_only,
        },
        &prompt->talker, error);
  }

  [[nodiscard]] BaseAudioFeatures* PrepareBaseAudio(const AudioBuffer& audio,
                                                    std::string* error) {
    if (audio.samples.empty()) {
      SetError(error, "Qwen3-TTS Base requires reference audio");
      return nullptr;
    }
    if (speaker_encoder_ == nullptr || speech_encoder_ == nullptr) {
      SetError(error, "Qwen3-TTS Base encoders are not initialized");
      return nullptr;
    }
    for (auto it = base_audio_cache_.begin(); it != base_audio_cache_.end();
         ++it) {
      if (SameAudio((*it)->audio, audio)) {
        if (it != base_audio_cache_.begin()) {
          std::rotate(base_audio_cache_.begin(), it, it + 1);
        }
        return base_audio_cache_.front().get();
      }
    }

    SpeakerEncoderOutput speaker;
    if (!speaker_encoder_->Encode(audio, &speaker, error)) {
      return nullptr;
    }
    base_audio_cache_.insert(
        base_audio_cache_.begin(),
        std::make_unique<BaseAudioFeatures>(
            BaseAudioFeatures{audio, std::move(speaker), nullptr}));
    if (base_audio_cache_.size() > kMaxCachedBaseVoices) {
      base_audio_cache_.pop_back();
    }
    return base_audio_cache_.front().get();
  }

  [[nodiscard]] bool PrepareBaseReference(
      const SynthesisRequest& request, BaseAudioFeatures& features,
      std::vector<std::uint32_t>* reference_ids,
      SpeechEncoderOutput* reference_codes, std::string* error) {
    if (request.reference_text.empty()) {
      SetError(error, "Qwen3-TTS Base ICL requires reference text");
      return false;
    }
    if (!tokenizer_.EncodeReferencePrompt(request.reference_text, reference_ids,
                                          error)) {
      return false;
    }
    if (features.speech != nullptr) {
      *reference_codes = *features.speech;
      return true;
    }
    auto encoded = std::make_unique<SpeechEncoderOutput>();
    if (!speech_encoder_->Encode(request.reference_audio, encoded.get(),
                                 error)) {
      return false;
    }
    *reference_codes = *encoded;
    features.speech = std::move(encoded);
    return true;
  }

  [[nodiscard]] bool FitsContext(const TalkerPromptOutput& prompt,
                                 std::size_t maximum_new_tokens,
                                 std::string* error) const {
    const std::size_t available =
        maximum_context_tokens_ -
        std::min(prompt.tokens, maximum_context_tokens_);
    if (maximum_new_tokens <= available) {
      return true;
    }
    SetError(error,
             "Qwen3-TTS prompt plus generated tokens exceeds native context "
             "capacity");
    return false;
  }

  [[nodiscard]] bool GenerateCodecFrames(
      const SynthesisRequest& request, const TalkerPromptOutput& prompt,
      const CancellationCheck& is_cancelled, TalkerGenerationOutput* generated,
      std::string* error, const NextTextEmbedding& next_text = {}) {
    const SamplingOptions& sampling = request.sampling;
    if (!talker_->Generate(prompt, request.max_new_tokens, sampling,
                           is_cancelled, generated, error, {}, next_text)) {
      return false;
    }
    if (generated->frames != 0 && generated->code_groups == 16 &&
        generated->codes.size() == generated->frames * generated->code_groups) {
      return true;
    }
    SetError(error, "Qwen3-TTS native talker produced invalid codec frames");
    return false;
  }

  [[nodiscard]] bool Decode(const NativePrompt& prompt,
                            const TalkerGenerationOutput& generated,
                            SynthesisResult* result, std::string* error) {
    std::vector<std::uint32_t> decoder_codes;
    std::span<const std::uint32_t> codes_to_decode = generated.codes;
    std::size_t decoder_frames = generated.frames;
    if (prompt.prepend_reference_audio) {
      decoder_codes.reserve(prompt.reference_codes.codes.size() +
                            generated.codes.size());
      decoder_codes.insert(decoder_codes.end(),
                           prompt.reference_codes.codes.begin(),
                           prompt.reference_codes.codes.end());
      decoder_codes.insert(decoder_codes.end(), generated.codes.begin(),
                           generated.codes.end());
      codes_to_decode = decoder_codes;
      decoder_frames += prompt.reference_codes.frames;
    }

    SpeechDecoderOutput audio;
    if (!(prompt.prepend_reference_audio
              ? decoder_->DecodeAfterReference(codes_to_decode, decoder_frames,
                                               prompt.reference_codes.frames,
                                               &audio, error)
              : decoder_->Decode(codes_to_decode, decoder_frames, &audio,
                                 nullptr, error))) {
      return false;
    }
    PopulateResult(generated, std::move(audio), result);
    return true;
  }

  static void PopulateResult(const TalkerGenerationOutput& generated,
                             SpeechDecoderOutput audio,
                             SynthesisResult* result) {
    result->sample_rate = audio.sample_rate;
    result->code_groups = static_cast<std::uint32_t>(generated.code_groups);
    result->samples = std::move(audio.samples);
    result->sample_count = result->samples.size();
    result->codes.reserve(generated.codes.size());
    for (const std::uint32_t code : generated.codes) {
      result->codes.push_back(static_cast<std::int32_t>(code));
    }
  }

  std::size_t maximum_context_tokens_;
  ModelVariant variant_;
  PromptBuilder prompt_builder_{nullptr};
  Tokenizer tokenizer_;
  SynthesisDevice device_{SynthesisDevice::kGpu};
  static constexpr std::size_t kMaxCachedBaseVoices = 8;
  TalkerQuantMode quant_{TalkerQuantMode::kBf16};
  std::unique_ptr<TalkerBackend> talker_;
  std::unique_ptr<SpeechDecoderBackend> decoder_;
  std::unique_ptr<SpeechEncoderBackend> speech_encoder_;
  std::unique_ptr<SpeakerEncoderBackend> speaker_encoder_;
  std::vector<std::unique_ptr<BaseAudioFeatures>> base_audio_cache_;
};

std::unique_ptr<SynthesisHipRuntime> SynthesisHipRuntime::Create(
    const std::string& model_root, std::size_t maximum_context_tokens,
    ModelVariant variant, std::string* error, SynthesisDevice device,
    TalkerQuantMode quant) {
  auto impl = Impl::Create(model_root, maximum_context_tokens, variant, error,
                           device, quant);
  if (impl == nullptr) {
    return nullptr;
  }
  return std::unique_ptr<SynthesisHipRuntime>(
      new SynthesisHipRuntime(std::move(impl)));
}

SynthesisHipRuntime::SynthesisHipRuntime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

SynthesisHipRuntime::~SynthesisHipRuntime() = default;

bool SynthesisHipRuntime::Generate(const SynthesisRequest& request,
                                   const CancellationCheck& is_cancelled,
                                   SynthesisResult* result,
                                   std::string* error) {
  return impl_->Generate(request, is_cancelled, result, error);
}

}  // namespace gufo::models::qwen3_tts::hip
