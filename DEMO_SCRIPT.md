# 🎤 NLP Hackathon - Demo Script & Tech Explainer

## 💡 The "Elevator Pitch" (What is this?)
"We built **TweetGuard AI**, an intelligent system that automatically detects hate speech and offensive language on Twitter. Unlike simple keyword filters that fail on sarcasm or slang, our AI reads the *context* of the entire sentence to make accurate decisions in milliseconds."

---

## 🔧 The Technology (Simple Explanation)

### 1. The Brain: DistilBERT 🧠
*   **What it is**: A "Transformer" model (like a mini-ChatGPT).
*   **Why we used it**: It's fast (Distilled) but smart (BERT). It understands that *"I will kill you"* is a threat, but *"You killed that joke!"* is a compliment.
*   **Key Stat**: 66 Million parameters fine-tuned on 24,000+ tweets.

### 2. The Engine: PyTorch 🔥
*   **Role**: The deep learning framework that powers the training and prediction.
*   **Optimization**: We used **Class Weighting** to handle the imbalance (since hate speech is rare, we told the model to pay 13x more attention to it during training).

### 3. The Interface: Streamlit 💻
*   **Role**: The web app you see.
*   **Features**: Real-time analysis, confidence scores, and probability visualization.

---

## 🧪 How We Built It (Methodology)

1.  **Data Preprocessing**:
    *   We kept **CAPITALIZATION** and **Punctuation!!!** because they indicate emotion (anger/shouting).
    *   We replaced URLs and @mentions to reduce noise.
    *   *Judge Tip*: "We found that stripping punctuation actually hurt accuracy, so we built a custom preprocessor to preserve emotional signals."

2.  **Training Strategy**:
    *   **Problem**: The dataset was 77% offensive but only 5% hate speech.
    *   **Solution**: We used a **Weighted Cross-Entropy Loss**.
    *   *Analogy*: "It's like studying for a test where the hardest questions are worth 10x points. The model learned to focus on the hard stuff (hate speech)."

3.  **Performance**:
    *   **Accuracy**: ~90-92%
    *   **Latency**: <50ms per tweet (Real-time ready)

---

## 🏆 Why We Win
1.  **End-to-End Solution**: Not just a notebook, but a deployed, working app.
2.  **Smart Engineering**: Handled class imbalance and optimized for speed.
3.  **User Experience**: Professional, clean, and easy to use.
