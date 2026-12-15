// SPDX-License-Identifier: Apache-2.0
// Unified full-duplex slot contracts.
//
// EchoRobustVad, MiniCPM-o 4.5 and Fish Realtime1-Mini ATD all drive the same
// four logical slots: ear/eye perception, the brain, and streaming mouth, with
// turn detection and speaker verification as cross-cutting seams. These
// interfaces are the single strongly-typed contract between the wire session
// and any native engine; session plumbing must not be duplicated per engine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace umminfer::duplex {

// One turn transition emitted by a detector. kContinueListening is the idle
// result for audio that does not end or interrupt a turn.
enum class TurnDecision : std::uint8_t {
  kContinueListening,
  kEndOfTurn,
  kBargeIn,
  kBackchannel,
};

struct TurnSignal {
  TurnDecision decision = TurnDecision::kContinueListening;
  float confidence = 1.0f;
  // Number of PCM bytes from the pushed chunk consumed by this transition.
  std::size_t bytes_consumed = 0;
};

// Streaming endpoint/barge-in detector. Implementations accept mono PCM16 and
// may run their own framing; every call returns the transitions produced.
struct ITurnDetector {
  virtual ~ITurnDetector() = default;
  virtual std::vector<TurnSignal> push_audio(const std::int16_t* pcm,
                                             std::size_t n, int sample_rate) = 0;
  virtual void reset() = 0;
};

struct SpeakerMatch {
  // Cosine similarity in [-1, 1] against the enrolled voiceprint.
  float score = 0.0f;
  float threshold = 0.0f;
  bool accepted = true;
};

// Voiceprint enrollment and verification. A verifier is stateless across calls
// except for the single enrolled print; verify() is const and fail-closed.
struct ISpeakerVerifier {
  virtual ~ISpeakerVerifier() = default;
  virtual bool enroll(const std::int16_t* pcm, std::size_t n,
                     int sample_rate) = 0;
  virtual void clear() = 0;
  virtual bool enrolled() const = 0;
  virtual SpeakerMatch verify(const std::int16_t* pcm, std::size_t n,
                              int sample_rate) const = 0;
};

// Sinks for streaming engine output.
using TokenSink = std::function<void(std::string_view token)>;
using AudioSink =
    std::function<void(const std::int16_t* pcm, std::size_t n, int sample_rate)>;

// Ear + eye perception slot: streaming audio and optional vision frames in,
// turn transitions out. Vision frames are packed RGB24.
struct IDuplexEarEye {
  virtual ~IDuplexEarEye() = default;
  virtual std::vector<TurnSignal> push_audio(const std::int16_t* pcm,
                                            std::size_t n, int sample_rate) = 0;
  virtual void push_vision_frame(const std::uint8_t* rgb24, int width,
                                 int height) = 0;
  virtual void reset() = 0;
};

// Brain slot: one utterance/observation in, streamed text tokens out.
struct IDuplexBrain {
  virtual ~IDuplexBrain() = default;
  virtual void respond(std::string_view transcript, TokenSink on_token) = 0;
  virtual void cancel() = 0;
};

// Mouth slot: text in, streamed PCM16 out through the sink.
struct IStreamingMouth {
  virtual ~IStreamingMouth() = default;
  virtual void speak(std::string_view text, AudioSink on_audio) = 0;
  virtual void cancel() = 0;
};

}  // namespace umminfer::duplex
