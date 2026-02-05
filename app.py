import streamlit as st
import pandas as pd
import os
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from langchain.schema import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import plotly.express as px

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="CookingAI - Your Personal Recipe Assistant",
    page_icon="👨‍🍳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid;
    }
    
    .user-message {
        background-color: #f0f2f6;
        border-left-color: #4ECDC4;
    }
    
    .bot-message {
        background-color: #e8f5e8;
        border-left-color: #FF6B6B;
        color: #2d3436;
    }
    
    .recipe-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 4px solid #4ECDC4;
    }
    
    .stats-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .stTextInput > div > div > input {
        border-radius: 25px;
        border: 2px solid #4ECDC4;
        padding: 0.5rem 1rem;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    .sidebar-content {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .tool-section {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #4ECDC4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_api_key():
    """Get OpenAI API key from environment or secrets"""
    try:
        if hasattr(st, 'secrets') and "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except:
        pass
    
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return api_key
    
    return None

@st.cache_data
def get_organization():
    """Get OpenAI organization from environment (optional)"""
    try:
        if hasattr(st, 'secrets') and "OPENAI_ORGANIZATION" in st.secrets:
            return st.secrets["OPENAI_ORGANIZATION"]
    except:
        pass
    
    return os.getenv("OPENAI_ORGANIZATION")

@st.cache_data
def load_recipe_data(csv_path: str) -> pd.DataFrame:
    """Load and preprocess recipe data with caching"""
    try:
        df = pd.read_csv(csv_path)
        
        required_cols = ["title", "ingredients", "directions"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
            df[col] = df[col].fillna("")
        
        df = df.reset_index(drop=True)
        df['id'] = df.index.astype(str)
        df['text'] = df.apply(
            lambda row: f"{row['title']}\nIngredients: {row['ingredients']}\nDirections: {row['directions']}", 
            axis=1
        )
        
        return df
        
    except FileNotFoundError:
        raise FileNotFoundError(f"Recipe dataset file '{csv_path}' not found.")
    except Exception as e:
        raise Exception(f"Error loading data: {str(e)}")

@st.cache_data
def calculate_dataset_stats(df: pd.DataFrame) -> Dict:
    """Calculate dataset statistics with caching"""
    all_ingredients = []
    for ingredients in df['ingredients'].dropna():
        all_ingredients.extend([ing.strip().lower() for ing in ingredients.split(',')])
    
    ingredient_counts = pd.Series(all_ingredients).value_counts().head(10)
    
    return {
        'total_recipes': len(df),
        'avg_ingredients': df['ingredients'].str.split(',').str.len().mean(),
        'avg_directions_length': df['directions'].str.len().mean(),
        'most_common_ingredients': ingredient_counts.to_dict()
    }

@st.cache_data
def get_ingredient_substitutions() -> Dict[str, List[str]]:
    """Common ingredient substitutions database"""
    return {
        'milk': ['almond milk', 'oat milk', 'soy milk', 'coconut milk'],
        'butter': ['margarine', 'coconut oil', 'olive oil', 'vegetable oil'],
        'heavy cream': ['half-and-half', 'milk + butter', 'coconut cream'],
        'sour cream': ['greek yogurt', 'plain yogurt', 'crème fraîche'],
        'cream cheese': ['greek yogurt', 'cottage cheese', 'ricotta cheese'],
        'yogurt': ['sour cream', 'buttermilk', 'applesauce'],
        'egg': ['1 tbsp ground flaxseed + 3 tbsp water', '1/4 cup applesauce'],
        'sugar': ['honey', 'maple syrup', 'agave nectar', 'stevia'],
        'all-purpose flour': ['whole wheat flour', 'almond flour', 'oat flour'],
        'vegetable oil': ['canola oil', 'olive oil', 'coconut oil']
    }

@st.cache_resource
def initialize_rag_system(csv_path: str, api_key: str, organization: Optional[str] = None):
    """Initialize RAG system with caching"""
    return RecipeRAGSystem(csv_path, api_key, organization)

class RecipeRAGSystem:
    def __init__(self, csv_path: str, api_key: str, organization: Optional[str] = None, persist_dir: str = "vectorstore_db"):
        self.csv_path = csv_path
        self.persist_dir = persist_dir
        self.api_key = api_key
        self.organization = organization
        self.df = load_recipe_data(csv_path)
        
        embedding_kwargs = {"openai_api_key": api_key}
        llm_kwargs = {
            "model": "gpt-3.5-turbo",
            "temperature": 0.3,
            "max_tokens": 1000,
            "openai_api_key": api_key
        }
        
        if organization:
            embedding_kwargs["openai_organization"] = organization
            llm_kwargs["openai_organization"] = organization
        
        self.embeddings = OpenAIEmbeddings(**embedding_kwargs)
        self.llm = ChatOpenAI(**llm_kwargs)
        self.vectorstore = self._initialize_vectorstore()
        self._ensure_recipes_loaded()

    def _initialize_vectorstore(self):
        """Initialize or load the Chroma vector store"""
        os.makedirs(self.persist_dir, exist_ok=True)
        return Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings,
            collection_name="recipes_csv"
        )

    def _ensure_recipes_loaded(self):
        """Ensure recipes are loaded into vectorstore"""
        if self.vectorstore._collection.count() == 0:
            documents = []
            for _, row in self.df.iterrows():
                doc = Document(
                    page_content=row['text'],
                    metadata={'title': row['title'], 'id': row['id']}
                )
                documents.append(doc)
            
            batch_size = 100
            for i in range(0, len(documents), batch_size):
                self.vectorstore.add_documents(documents[i:i + batch_size])

    def get_dataset_stats(self) -> Dict:
        """Get statistics about the dataset using cached function"""
        return calculate_dataset_stats(self.df)

    @st.cache_data
    def query_recipes(_self, question: str) -> Tuple[str, List[Document]]:
        """Retrieve relevant recipes and generate answer with caching"""
        try:
            retriever = _self.vectorstore.as_retriever(search_kwargs={"k": 5})
            relevant_docs = retriever.get_relevant_documents(question)
            
            if not relevant_docs:
                return "No relevant recipes found. Please try a different question.", []
            
            context = "\n\n---\n\n".join(
                f"Recipe {i+1}:\n{doc.page_content}" 
                for i, doc in enumerate(relevant_docs)
            )
            
            prompt = f"""
            You are CookingAI, a friendly cooking assistant.
            Use ONLY the provided recipes to answer the user's question.
            If the question can't be answered with these recipes, say so politely.
            
            USER QUESTION: {question}
            
            RELEVANT RECIPES:
            {context}
            
            Please provide:
            1. A friendly greeting
            2. A direct answer to the question
            3. Recipe title(s) used
            4. Key steps or ingredients
            5. Any helpful cooking tips
            """
            
            response = _self.llm.invoke(prompt).content
            return response, relevant_docs
            
        except Exception as e:
            return f"Sorry, I encountered an error: {str(e)}", []


    def find_ingredient_substitutions(self, ingredient: str) -> List[str]:
        """Find substitutions for a given ingredient"""
        substitutions_db = get_ingredient_substitutions()
        ingredient_lower = ingredient.lower().strip()
        
        if ingredient_lower in substitutions_db:
            return substitutions_db[ingredient_lower]
        
        for key, subs in substitutions_db.items():
            if ingredient_lower in key or key in ingredient_lower:
                return subs
        
        try:
            prompt = f"Suggest 3-5 ingredient substitutions for: {ingredient}"
            response = self.llm.invoke(prompt).content
            return [sub.strip() for sub in response.split(',')][:5]
        except:
            return ["No substitutions found", "Try searching online"]



def initialize_session_state():
    """Initialize session state variables"""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'selected_question' not in st.session_state:
        st.session_state.selected_question = None
    if 'api_key_validated' not in st.session_state:
        st.session_state.api_key_validated = False
    if 'user_input' not in st.session_state:
        st.session_state.user_input = ""
    if 'active_tool' not in st.session_state:
        st.session_state.active_tool = None
    if 'inventory_ingredients' not in st.session_state:
        st.session_state.inventory_ingredients = ""

def render_chat_messages():
    """Render chat messages"""
    for message in st.session_state.messages:
        with st.container():
            if message["role"] == "user":
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You:</strong> {message["content"]}
                    <br><small>{message["timestamp"].strftime("%H:%M")}</small>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message bot-message">
                    <strong>🤖 CookingAI:</strong> {message["content"]}
                    <br><small>{message["timestamp"].strftime("%H:%M")}</small>
                </div>
                """, unsafe_allow_html=True)
                
                if "recipes" in message and message["recipes"]:
                    with st.expander("📋 View Relevant Recipes"):
                        for i, doc in enumerate(message["recipes"], 1):
                            st.markdown(f"**Recipe {i}:**")
                            st.text(doc.page_content)
                            st.markdown("---")

def render_sidebar(rag_system: Optional[RecipeRAGSystem], api_key: str, organization: Optional[str]):
    """Render sidebar content with tools section"""
    with st.sidebar:
        st.markdown("## 🔧 Settings")
        
        if api_key:
            st.success("✅ API Key Configured")
            if organization:
                st.info(f"🏢 Organization: {organization[:20]}...")
        
        st.markdown("## 🧰 Tools")
        
        tool_options = {
            "None": "Select a tool",
            "substituter": "🔁 Ingredient Substituter"
        }
        
        selected_tool = st.selectbox(
            "Choose a tool:",
            options=list(tool_options.keys()),
            format_func=lambda x: tool_options[x],
            key="tool_selector"
        )
        st.session_state.active_tool = selected_tool
        
        if selected_tool == "substituter":
            st.markdown("### 🔁 Ingredient Substituter")
            ingredient_input = st.text_input(
                "Enter ingredient:",
                placeholder="e.g., milk, eggs, butter...",
                key="ingredient_substituter"
            )
            
            if st.button("🔍 Find Substitutes"):
                if ingredient_input and rag_system:
                    with st.spinner("Finding substitutions..."):
                        substitutions = rag_system.find_ingredient_substitutions(ingredient_input)
                        if substitutions:
                            st.markdown("### 🔄 Suggested Substitutions:")
                            for i, sub in enumerate(substitutions, 1):
                                st.markdown(f"**{i}.** {sub}")
                        else:
                            st.warning("No substitutions found.")
                else:
                    st.warning("Please enter an ingredient.")
        
            
        
        if rag_system:
            st.markdown("## 📊 Dataset Statistics")
            try:
                stats = rag_system.get_dataset_stats()
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Recipes", f"{stats['total_recipes']:,}")
                with col2:
                    st.metric("Avg Ingredients", f"{stats['avg_ingredients']:.1f}")
                
                st.markdown("### 🥕 Top Ingredients")
                if stats['most_common_ingredients']:
                    ingredients_df = pd.DataFrame(
                        list(stats['most_common_ingredients'].items()),
                        columns=['Ingredient', 'Count']
                    )
                    fig = px.bar(
                        ingredients_df.head(5), 
                        x='Count', 
                        y='Ingredient',
                        orientation='h',
                        color='Count',
                        color_continuous_scale='viridis'
                    )
                    fig.update_layout(height=300, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error loading statistics: {str(e)}")
        
        st.markdown("## 🚀 Quick Actions")
        if st.button("🔄 Clear Chat"):
            st.session_state.messages = []
            st.rerun()
        
        st.markdown("## 💡 Sample Questions")
        sample_questions = [
            "How do I make creamy corn?",
            "What's in strawberry pie?",
            "How long should I bake cookies?",
            "Show me pasta recipes",
            "What can I make with chicken?"
        ]
        
        for question in sample_questions:
            if st.button(f"💬 {question}", key=f"sample_{question}"):
                st.session_state.selected_question = question
                st.session_state.user_input = question
                st.rerun()

def main():
    initialize_session_state()

    st.markdown("""
    <div class="main-header">
        <h1>👨‍🍳 CookingAI</h1>
        <p>Your Personal Recipe Assistant powered by AI</p>
    </div>
    """, unsafe_allow_html=True)

    api_key = get_api_key()
    organization = get_organization()
    
    if not api_key:
        st.markdown("""
        <div class="recipe-card">
            <h3>🔑 OpenAI API Key Required</h3>
            <p>Please enter your OpenAI API key to use CookingAI:</p>
        </div>
        """, unsafe_allow_html=True)
        
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Get your API key from https://platform.openai.com/account/api-keys"
        )
        
        if api_key:
            st.session_state.api_key_validated = True
            st.rerun()
        else:
            st.stop()

    if st.session_state.rag_system is None and api_key:
        with st.spinner("🔄 Initializing CookingAI..."):
            try:
                st.session_state.rag_system = initialize_rag_system(
                    csv_path="RecipeNLG_dataset.csv",
                    api_key=api_key,
                    organization=organization
                )
            except FileNotFoundError:
                st.error("❌ Recipe dataset file not found!")
                st.info("Please upload RecipeNLG_dataset.csv to your project directory.")
                st.stop()
            except Exception as e:
                st.error(f"❌ Failed to initialize: {str(e)}")
                st.stop()

    render_sidebar(st.session_state.rag_system, api_key, organization)

    if st.session_state.rag_system is None:
        st.markdown("""
        <div class="recipe-card">
            <h3>🚀 Welcome to CookingAI!</h3>
            <p>Please configure your API key and upload your recipe dataset.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    st.markdown("## 💬 Chat with CookingAI")
    render_chat_messages()

    col1, col2 = st.columns([6, 1])
    
    default_value = st.session_state.user_input
    if st.session_state.selected_question:
        default_value = st.session_state.selected_question
        st.session_state.selected_question = None
    
    with col1:
        user_input = st.text_input(
            "Ask me anything about recipes...",
            placeholder="e.g., How do I make chocolate cake?",
            key="user_input_field",
            value=default_value
        )
        st.session_state.user_input = user_input
    
    with col2:
        send_button = st.button("Send 🚀")

    if send_button and user_input:
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "timestamp": datetime.now()
        })
        
        with st.spinner("🤔 CookingAI is thinking..."):
            response, relevant_docs = st.session_state.rag_system.query_recipes(user_input)
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "timestamp": datetime.now(),
                "recipes": relevant_docs
            })
        
        st.session_state.user_input = ""
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; margin-top: 2rem;">
        <p>🍳 CookingAI - Made with ❤️ using Streamlit & OpenAI</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()