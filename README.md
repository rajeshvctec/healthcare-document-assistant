# Healthcare Document Assistant

An AI-powered document assistant for healthcare professionals. Upload clinical SOPs, FDA guidelines, or hospital policy documents and ask questions in plain English — with full conversation memory.

## Demo
Upload any healthcare PDF and ask questions like:
- "What are the data backup requirements?"
- "How often should audits be conducted?"
- "What happens if there is a data breach?"

## Tech Stack
- **LLM:** OpenAI GPT-4o-mini
- **RAG Framework:** LangChain
- **Vector Store:** ChromaDB
- **Memory:** ConversationBufferMemory
- **Frontend:** Streamlit
- **Language:** Python 3.9+

## Features
- Upload multiple PDFs via UI
- Conversation memory across questions
- Source citations with every answer
- Session isolation per user
- Medical disclaimer included
- HIPAA/FDA compliance document ready

## Setup

1. Clone the repo
```bash
git clone https://github.com/rajeshvalluri/healthcare-document-assistant.git
cd healthcare-document-assistant
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Add your OpenAI API key
```bash
echo "OPENAI_API_KEY=your-key-here" > .env
```

4. Launch the app
```bash
streamlit run app.py
```

5. Upload your PDF via the sidebar and start asking questions

## Use Cases
- Clinical SOP Q&A
- FDA guideline search
- Hospital policy assistant
- Drug package insert lookup
- HIPAA compliance document search

## Author
Built by Rajesh Valluri — AI Engineer with 14 years at GE Healthcare
