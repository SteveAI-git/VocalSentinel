let ws;
let audioContext;
let processor;
let mediaStream;
let isStreaming = false;

const WS_URL = "ws://127.0.0.1:8000/ws/analyze";
const TARGET_SAMPLE_RATE = 16000;
const BUFFER_SIZE = 4096;

// Silence threshold & smoothing parameters
const SPEECH_RMS_THRESHOLD = 0.012;
const SPEECH_HOLDOVER_MS = 900;
const SMOOTHING_WINDOW = 3;
const MAX_HISTORY_ITEMS = 25;

const state = {
    lastSpeechMs: 0,
    recentSyntheticScores: [],
    smoothedIsSynthetic: null,
    sendTimestamps: [],
    lastLoggedVerdict: null,
    lastLogMs: 0,
    historyItems: [],
};

function getEl(id) {
    return document.getElementById(id);
}

function setVerdict(label, boxClass, explanation) {
    const status = getEl("status");
    const explainEl = getEl("verdictExplanation");
    if (status) {
        status.innerText = label;
        status.className = boxClass ? `status-box ${boxClass}` : "status-box";
    }
    if (explainEl) {
        explainEl.innerText = explanation;
    }
}

function showError(message) {
    const el = getEl("errorNotice");
    if (!el) return;
    if (message) {
        el.innerText = message;
        el.classList.add("visible");
    } else {
        el.innerText = "";
        el.classList.remove("visible");
    }
}

function updateVoiceActivity(inputData) {
    let sumSq = 0;
    for (let i = 0; i < inputData.length; i++) {
        sumSq += inputData[i] * inputData[i];
    }
    const rms = Math.sqrt(sumSq / inputData.length);
    const db = rms > 1e-6 ? 20 * Math.log10(rms) : -60;
    const clampedDb = Math.max(-60, Math.min(0, db));
    const pct = Math.round(((clampedDb + 60) / 60) * 100);

    const now = performance.now();
    const isSpeakingNow = rms >= SPEECH_RMS_THRESHOLD;
    if (isSpeakingNow) {
        state.lastSpeechMs = now;
    }
    const withinHoldover = (now - state.lastSpeechMs) <= SPEECH_HOLDOVER_MS;

    const fill = getEl("micLevelFill");
    const label = getEl("activityState");
    if (fill) fill.style.width = `${pct}%`;
    if (label) {
        if (isSpeakingNow) {
            label.innerText = "Picking up speech";
            label.classList.add("is-speaking");
        } else if (withinHoldover) {
            label.innerText = "Listening...";
            label.classList.remove("is-speaking");
        } else {
            label.innerText = "Quiet";
            label.classList.remove("is-speaking");
        }
    }

    return withinHoldover;
}

function addHistoryItem(verdictLabel, confidenceText, latencyMs) {
    const now = Date.now();
    const changed = state.lastLoggedVerdict !== verdictLabel;
    if (!changed && now - state.lastLogMs < 4000) {
        return;
    }
    state.lastLoggedVerdict = verdictLabel;
    state.lastLogMs = now;

    const time = new Date(now).toLocaleTimeString([], {
        hour12: false,
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
    });
    const lang = getEl("contextSelect")?.value || "Auto";
    const latText = typeof latencyMs === "number" ? ` · ${Math.round(latencyMs)} ms` : "";

    state.historyItems.unshift({
        time,
        verdict: verdictLabel,
        meta: `${confidenceText} · ${lang}${latText}`,
    });
    if (state.historyItems.length > MAX_HISTORY_ITEMS) {
        state.historyItems.pop();
    }
    renderHistory();
}

function renderHistory() {
    const list = getEl("historyList");
    if (!list) return;
    if (state.historyItems.length === 0) {
        list.innerHTML = `<li class="history-empty">No checks recorded yet.</li>`;
        return;
    }
    list.innerHTML = state.historyItems
        .map(
            (item) => `
        <li>
            <span><strong>${item.verdict}</strong> <span class="mono">(${item.time})</span></span>
            <span class="tabular">${item.meta}</span>
        </li>`
        )
        .join("");
}

function clearHistory() {
    state.historyItems = [];
    renderHistory();
}

async function toggleStream() {
    const btn = getEl("toggleBtn");

    if (!isStreaming) {
        showError("");
        setVerdict(
            "Connecting...",
            "quiet",
            "Opening a live connection to the voice analyzer."
        );

        ws = new WebSocket(WS_URL);

        ws.onopen = async () => {
            try {
                mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
                audioContext = new (window.AudioContext || window.webkitAudioContext)({
                    sampleRate: TARGET_SAMPLE_RATE,
                });

                const srEl = getEl("sampleRateValue");
                if (srEl) srEl.innerText = `${audioContext.sampleRate} Hz`;

                isStreaming = true;
                state.lastSpeechMs = 0;
                state.recentSyntheticScores = [];
                state.smoothedIsSynthetic = null;
                state.sendTimestamps = [];
                state.lastLoggedVerdict = null;
                state.lastLogMs = 0;

                btn.innerText = "Stop Monitoring";
                btn.classList.add("is-active");
                setVerdict(
                    "Listening...",
                    "quiet",
                    "Speak normally into your microphone to begin checking."
                );

                const source = audioContext.createMediaStreamSource(mediaStream);
                processor = audioContext.createScriptProcessor(BUFFER_SIZE, 1, 1);
                source.connect(processor);
                processor.connect(audioContext.destination);

                processor.onaudioprocess = (e) => {
                    const inputData = e.inputBuffer.getChannelData(0);
                    updateVoiceActivity(inputData);

                    if (ws && ws.readyState === WebSocket.OPEN) {
                        const pcm16 = new Int16Array(inputData.length);
                        for (let i = 0; i < inputData.length; i++) {
                            pcm16[i] = Math.max(-1, Math.min(1, inputData[i])) * 0x7FFF;
                        }
                        state.sendTimestamps.push(performance.now());
                        if (state.sendTimestamps.length > 20) state.sendTimestamps.shift();
                        ws.send(pcm16.buffer);
                    }
                };
            } catch (err) {
                showError(`Microphone access failed: ${err.message || "Permission denied."}`);
                stopStream();
            }
        };

        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            const confText = getEl("confidence");

            let latencyMs = null;
            if (state.sendTimestamps.length > 0) {
                latencyMs = Math.max(0, performance.now() - state.sendTimestamps.shift());
                const latEl = getEl("latencyValue");
                if (latEl) latEl.innerText = `${Math.round(latencyMs)} ms`;
            }

            const hasRecentSpeech = (performance.now() - state.lastSpeechMs) <= SPEECH_HOLDOVER_MS;
            if (!hasRecentSpeech) {
                state.recentSyntheticScores = [];
                state.smoothedIsSynthetic = null;
                if (confText) confText.innerText = "Confidence: --%";
                setVerdict(
                    "Quiet (No Speech)",
                    "quiet",
                    "Room sounds quiet. Speak normally or move closer to your microphone."
                );
                return;
            }

            const rawSynthetic = data.scores && typeof data.scores.synthetic === "number"
                ? data.scores.synthetic
                : (data.is_synthetic ? data.confidence / 100 : 1 - data.confidence / 100);

            state.recentSyntheticScores.push(rawSynthetic);
            if (state.recentSyntheticScores.length > SMOOTHING_WINDOW) {
                state.recentSyntheticScores.shift();
            }

            const avgSynthetic =
                state.recentSyntheticScores.reduce((acc, v) => acc + v, 0) /
                state.recentSyntheticScores.length;

            // Mild hysteresis prevents rapid flipping on borderline noise
            if (state.smoothedIsSynthetic === null) {
                state.smoothedIsSynthetic = avgSynthetic > 0.5;
            } else if (state.smoothedIsSynthetic && avgSynthetic < 0.45) {
                state.smoothedIsSynthetic = false;
            } else if (!state.smoothedIsSynthetic && avgSynthetic > 0.55) {
                state.smoothedIsSynthetic = true;
            }

            const smoothedConfidence = state.smoothedIsSynthetic
                ? avgSynthetic * 100
                : (1 - avgSynthetic) * 100;
            const displayConfidence =
                state.recentSyntheticScores.length === 1
                    ? data.confidence
                    : smoothedConfidence.toFixed(1);

            if (confText) {
                confText.innerText = `Confidence: ${displayConfidence}%`;
            }

            if (state.smoothedIsSynthetic) {
                setVerdict(
                    "Synthetic / Fake Voice",
                    "fake",
                    "Signs of AI-generated or cloned speech were detected."
                );
                addHistoryItem("Synthetic / Fake Voice", `${displayConfidence}%`, latencyMs);
            } else {
                setVerdict(
                    "Real Voice",
                    "real",
                    "This voice sounds natural and live."
                );
                addHistoryItem("Real Voice", `${displayConfidence}%`, latencyMs);
            }
        };

        ws.onerror = () => {
            showError("Could not connect to the voice analyzer on ws://127.0.0.1:8000/ws/analyze. Make sure the backend server is running.");
        };

        ws.onclose = () => {
            stopStream();
        };
    } else {
        stopStream();
    }
}

function stopStream() {
    if (processor) {
        processor.disconnect();
        processor = null;
    }
    if (mediaStream) {
        mediaStream.getTracks().forEach((track) => track.stop());
        mediaStream = null;
    }
    if (audioContext) {
        audioContext.close();
        audioContext = null;
    }
    if (ws) {
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
            ws.close();
        }
        ws = null;
    }

    isStreaming = false;
    state.recentSyntheticScores = [];
    state.smoothedIsSynthetic = null;

    const btn = getEl("toggleBtn");
    const conf = getEl("confidence");
    const fill = getEl("micLevelFill");
    const activity = getEl("activityState");
    const latEl = getEl("latencyValue");

    setVerdict(
        "Ready to Check",
        "quiet",
        "Your microphone is off. Nothing is being recorded or analyzed."
    );
    if (btn) {
        btn.innerText = "Start Voice Check";
        btn.classList.remove("is-active");
    }
    if (conf) conf.innerText = "Confidence: --%";
    if (fill) fill.style.width = "0%";
    if (activity) {
        activity.innerText = "Mic off";
        activity.classList.remove("is-speaking");
    }
    if (latEl) latEl.innerText = "-- ms";
}

window.toggleStream = toggleStream;
window.stopStream = stopStream;

window.addEventListener("DOMContentLoaded", () => {
    const clearBtn = getEl("clearHistoryBtn");
    if (clearBtn) clearBtn.addEventListener("click", clearHistory);
    renderHistory();
});
