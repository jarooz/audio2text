import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.14.0";

env.allowLocalModels = false;

env.backends.onnx.wasm.numThreads = navigator.hardwareConcurrency || 4;

env.onnx.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.1/dist/";

env.logLevel = "error";

const audioInput = document.getElementById("audioFile");
const processButton = document.getElementById("processButton");
const status = document.getElementById("status");
const progress = document.getElementById("progress");
const transcriptField = document.getElementById("transcript");
const summaryField = document.getElementById("summary");

let asrPipeline;
let summaryPipeline;

const setStatus = (message) => {
  status.textContent = message;
};

const setProgress = (message) => {
  progress.textContent = message;
};

const loadPipelines = async () => {
  if (!asrPipeline) {
    setProgress("Loading speech model (Whisper small)...");
    asrPipeline = await pipeline(
      "automatic-speech-recognition",
      "Xenova/whisper-small",
      {
        chunk_length_s: 20,
        stride_length_s: 4,
      }
    );
  }
  if (!summaryPipeline) {
    setProgress("Loading summarization model...");
    summaryPipeline = await pipeline(
      "summarization",
      "Xenova/distilbart-cnn-12-6"
    );
  }
  setProgress("");
};

const decodeAudio = async (file) => {
  const arrayBuffer = await file.arrayBuffer();
  const audioContext = new AudioContext();
  const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
  return audioBuffer.getChannelData(0);
};

const buildMinutes = (summaryText) => {
  return `Summary\n${summaryText}\n\nAction Items\n- Review transcript for key decisions.\n- Share highlights with attendees.\n- Schedule follow-up if needed.`;
};

const generateTranscript = async (audioData) => {
  setStatus("Transcribing audio...");
  const result = await asrPipeline(audioData, {
    language: "en",
    task: "transcribe",
  });
  return result.text.trim();
};

const generateSummary = async (transcript) => {
  setStatus("Summarizing transcript...");
  const result = await summaryPipeline(transcript, {
    max_new_tokens: 180,
    min_new_tokens: 40,
  });
  return result[0].summary_text.trim();
};

const resetOutputs = () => {
  transcriptField.value = "";
  summaryField.value = "";
};

audioInput.addEventListener("change", () => {
  processButton.disabled = !audioInput.files.length;
  setStatus(audioInput.files.length ? "Ready to process." : "Choose an audio file to begin.");
  resetOutputs();
});

processButton.addEventListener("click", async () => {
  if (!audioInput.files.length) {
    return;
  }

  processButton.disabled = true;
  setStatus("Preparing models...");
  setProgress("");
  resetOutputs();

  try {
    await loadPipelines();
    const audioData = await decodeAudio(audioInput.files[0]);

    const transcript = await generateTranscript(audioData);
    transcriptField.value = transcript;

    const summaryText = await generateSummary(transcript);
    summaryField.value = buildMinutes(summaryText);

    setStatus("Done. You can download or copy the results.");
  } catch (error) {
    console.error(error);
    setStatus("Something went wrong. Please try a smaller file or refresh the page.");
  } finally {
    processButton.disabled = false;
    setProgress("");
  }
});
