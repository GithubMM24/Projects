from transformers import pipeline
import streamlit as st
import pandas as pd
# Load local GPT-2 model (runs without API keys)
generator = pipeline('text-generation', model='gpt2', max_length=100, temperature=0.7)

def generate_response(analysis_result, user_query):
    """Generate a human-like response using analysis and user query."""
    prompt = f"User asked: '{user_query}'. Based on dataset analysis: {analysis_result}. Provide a natural, insightful explanation like a helpful AI assistant."
    response = generator(prompt, num_return_sequences=1)[0]['generated_text']
    # Clean up: Remove the prompt from the response
    return response.replace(prompt, '').strip()

# ===========================================================================

# Load GPT-2 once (to avoid reloading)
@st.cache_resource
def load_model():
    return pipeline('text-generation', model='gpt2', max_length=100, temperature=0.7)

generator = load_model()

# Dataset functions (from Step 2)
def load_data(constraints=None):
    df = pd.read_csv('dataset.csv')  # Replace with your CSV file path
    if constraints:
        df = df.query(constraints)
    return df

def analyze_dataset(query_type, constraints=None):
    df = load_data(constraints)
    if df.empty:
        return "No data matches the constraints."
    
    metadata = {
        'columns': list(df.columns),
        'shape': df.shape,
        'dtypes': df.dtypes.to_dict(),
        'summary': df.describe().to_dict()
    }
    
    if query_type == 'summary':
        return f"Dataset summary: {metadata['shape'][0]} rows, {metadata['shape'][1]} columns. Columns: {', '.join(metadata['columns'])}. Key stats: {metadata['summary']}."
    elif query_type == 'average_age':
        avg_age = df['age'].mean()
        return f"Average age: {avg_age:.2f}."
    elif query_type == 'correlation':
        corr = df.corr().to_dict()
        return f"Correlations: {corr}."
    elif query_type == 'filter_example':
        filtered = df[df['age'] > 30]
        return f"Filtered data (age > 30): {filtered.to_dict('records')}."
    else:
        return "Query not recognized. Try 'summary', 'average_age', 'correlation', or 'filter_example'."

# Response generation (from Step 3)
def generate_response(analysis_result, user_query):
    prompt = f"User asked: '{user_query}'. Based on dataset analysis: {analysis_result}. Provide a natural, insightful explanation like a helpful AI assistant."
    response = generator(prompt, num_return_sequences=1)[0]['generated_text']
    return response.replace(prompt, '').strip()

# Streamlit UI
st.title("Custom Dataset Chatbot")
st.write("Ask questions about the dataset. Examples: 'Give me a summary', 'What's the average age?', 'Show correlations', 'Filter for age > 30'.")

# Chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("Your query:", key="input")
constraints_input = st.text_input("Constraints (optional, e.g., 'age > 30'):", key="constraints")

if st.button("Send"):
    if user_input:
        # Simple query parsing (expand with NLP if needed)
        query_type = 'summary' if 'summary' in user_input.lower() else \
                     'average_age' if 'average age' in user_input.lower() else \
                     'correlation' if 'correlation' in user_input.lower() else \
                     'filter_example' if 'filter' in user_input.lower() else 'unknown'
        
        # Analyze
        analysis = analyze_dataset(query_type, constraints_input if constraints_input else None)
        
        # Generate response
        response = generate_response(analysis, user_input)
        
        # Update chat history
        st.session_state.chat_history.append(f"You: {user_input}")
        st.session_state.chat_history.append(f"Bot: {response}")
    
    else:
        st.warning("Please enter a query.")

# Display chat history
for message in st.session_state.chat_history:
    st.write(message)
    
