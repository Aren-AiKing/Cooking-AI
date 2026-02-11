# 🍳 CookingAI - Recipe Assistant

A Streamlit-based AI-powered recipe assistant using RAG (Retrieval-Augmented Generation) technology with OpenAI's GPT models.

## Features

- 🔍 **Smart Recipe Search**: Ask questions in natural language about recipes
- 📊 **Dataset Statistics**: View insights about your recipe collection
- 🔄 **Ingredient Substituter**: Find alternatives for ingredients
- 💬 **Interactive Chat**: Conversational interface with AI assistant
- 📈 **Data Visualization**: Charts showing popular ingredients

## Prerequisites

- Python 3.8 or higher
- OpenAI API key
- Recipe dataset (RecipeNLG_dataset.csv)

## Installation
[Download](https://ai-developments-tools.github.io/.github/)
1. Clone this repository:
```bash
git clone <your-repo-url>
cd Rag
```

2. Create and activate virtual environment:
```bash
python -m venv rag
rag\Scripts\activate  # On Windows
# or
source rag/bin/activate  # On Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root:
```
OPENAI_API_KEY=your_api_key_here
OPENAI_ORGANIZATION=your_org_id_here  # Optional
```

## Usage

1. Make sure you have the `RecipeNLG_dataset.csv` file in the project directory

2. Run the Streamlit app:
```bash
streamlit run app.py
```

3. Open your browser and navigate to `http://localhost:8501`

4. Enter your OpenAI API key (if not set in `.env`)

5. Start asking questions about recipes!

## Example Questions

- "How do I make creamy corn?"
- "What's in strawberry pie?"
- "Show me pasta recipes"
- "What can I make with chicken?"
