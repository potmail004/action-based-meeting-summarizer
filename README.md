Requirements:
Windows 10/11
Python 3.8+
Deepgram API Key (for Speech-to-Text)
Hugging Face API Token (for Llama-3 summarization)


# 🎧 Deepgram + Llama 3 Audio Intelligence Pipeline

> **End-to-End Audio Intelligence System**  
> Speech-to-Text (Deepgram Nova 3) → NLP Postprocessing → Action-Based Summarization (Llama-3-8B-Instruct)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Deepgram](https://img.shields.io/badge/Deepgram-Nova--3-purple)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Llama--3--8B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 🧠 Overview

This project provides a **complete pipeline** that automatically converts meeting or phone call audio into a **structured, actionable summary** using state-of-the-art AI models.

It combines:

1. **Deepgram Nova-3 Speech-to-Text** for accurate transcription with diarization, timestamps, and punctuation.  
2. **Custom NLP Postprocessing** to clean and structure transcripts.  
3. **Llama 3 (8B-Instruct)** via Hugging Face API to generate **action-based summaries** with **prioritized tasks, decisions, and topics**.

---

## ⚙️ Features

- 🎙️ **Audio-to-Text** using Deepgram’s Nova-3 API  
- 🧹 **Speaker Diarization** and transcript cleanup  
- 🪶 **Automatic Summarization** with action, decision, and topic extraction  
- 🧩 **Modular Scripts** – run independently or in a full pipeline  
- ⚡ **One Command Execution** with `pipeline.py`  
- 💾 **JSON Outputs** for easy integration with dashboards or apps  