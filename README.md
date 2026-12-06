# MinimalVoiceAgent

A minimal C# voice agent: it listens to a microphone, transcribes speech locally, sends the text to an LLM with tool calling, and speaks the reply with a local text-to-speech model.

## What it does

- **Speech to text:** local Whisper (Whisper.net, `ggml-base.en-q5_1` by default) fed by Silero VAD speech segmentation.
- **LLM:** any OpenAI-compatible chat endpoint through Semantic Kernel. The bundled profile targets the xAI API (Grok) and reads the key from the `GROK_API_KEY` environment variable.
- **Tool calling:** example tools for date and time, calculator, reminders, system info, and Windows volume control (`Agent/ComputerToolFunctions.cs`).
- **Text to speech:** local Kokoro voices through KokoroSharp, played with SoundFlow.
- **Audio input:** can take cleaned microphone audio from the [clean-speech](https://github.com/calebtt/clean-speech) daemon (echo cancellation and noise suppression, details in [`docs/clean-speech-daemon.md`](docs/clean-speech-daemon.md)), or use a WebRTC APM path.
- Wake detection uses a fine-tuned DeBERTa classifier from the [MinimalTextClassifier](https://github.com/calebtt/MinimalTextClassifier) submodule (`models/deberta_v3_small_fine_tuned_int8.onnx` is loaded at startup, so train or supply it first).

## Tech stack

C# on .NET 8 (built with the .NET 9 SDK), Semantic Kernel, Whisper.net, KokoroSharp, SoundFlow, ONNX Runtime, NAudio, Serilog. CI builds and tests on Ubuntu with GitHub Actions.

## Build and run

```bash
git clone --recurse-submodules https://github.com/calebtt/MinimalVoiceAgent.git
cd MinimalVoiceAgent
export GROK_API_KEY=...        # or edit MinimalVoiceAgent/profiles/personal.json for another endpoint
dotnet test MinimalVoiceAgent.Tests/MinimalVoiceAgent.Tests.csproj
dotnet run --project MinimalVoiceAgent/MinimalVoiceAgent.csproj
```

For clean-speech daemon capture on Linux, run `scripts/setup-clean-speech-daemon.sh` once. The default settings in `sttsettings.json` turn daemon capture on. GPU packages (CUDA) are referenced, so an NVIDIA GPU is the expected setup.

## Status

Experimental and under active change. The profile's prompt and tools are tuned for one personal desktop, so expect to edit `profiles/personal.json`. Some tools only work on Windows.
