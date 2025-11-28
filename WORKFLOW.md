# 🔄 How It Works (The Simple Version)

Here is the step-by-step journey of a tweet in our system:

```mermaid
graph TD
    A[👤 User Inputs Tweet] -->|Type or Paste URL| B(🧹 Cleaning Station)
    B -->|"Removes junk (links, extra spaces)"| C{🧠 AI Brain}
    C -->|"Reads context & emotion"| D[📊 Decision Time]
    
    D -->|Safe?| E[🟢 Clean Content]
    D -->|Rude?| F[🟠 Offensive]
    D -->|Hate?| G[🔴 Hate Speech]
```

## 1. Input 📝
You give the app a tweet (like *"You are stupid!"*).

## 2. The Cleaning Station 🧹
Before the AI reads it, we clean up the mess:
*   We turn links like `https://...` into `[URL]` (so the AI doesn't get confused).
*   We keep **CAPITAL LETTERS** and **Exclamation Marks!!!** because they show anger.

## 3. The AI Brain (DistilBERT) 🧠
This is the magic part. We use a model called **DistilBERT**.
*   Think of it like a student who has read millions of books.
*   We "taught" this student specifically how to spot bullying by showing it 24,000 examples.
*   It looks at the *whole sentence*, not just keywords.

## 4. The Decision ⚖️
The AI gives a score for each category:
*   Hate Speech: 5%
*   Offensive: 92%
*   Clean: 3%

## 5. The Result 🛡️
The app shows you the highest score. In this case: **🟠 Offensive**.
