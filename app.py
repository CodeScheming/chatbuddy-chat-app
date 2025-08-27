import streamlit as st
from dotenv import load_dotenv
import os
import google.generativeai as genai
import json
from datetime import datetime
import time
import threading

# Load environment variables
load_dotenv()

# Configure the Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# --- Initialize the Generative Model ---
try:
    model = genai.GenerativeModel("gemini-1.5-flash")
except Exception as e:
    st.error(f"Error initializing model: {e}")
    st.stop()

# --- Streamlit App Setup ---
st.set_page_config(
    page_title="Gemini AI Chat App", 
    layout="wide",
    page_icon="🤖",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .user-message {
        background-color: #f0f2f6;
    }
    .assistant-message {
        background-color: #e6f7ff;
    }
    .conversation-item {
        padding: 0.5rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        cursor: pointer;
    }
    .conversation-item:hover {
        background-color: #f0f2f6;
    }
    .conversation-item.active {
        background-color: #e6f7ff;
        border-left: 3px solid #1f78ff;
    }
    .typing-indicator {
        display: flex;
        padding: 1rem;
    }
    .typing-dot {
        width: 8px;
        height: 8px;
        margin: 0 2px;
        background-color: #888;
        border-radius: 50%;
        animation: typing-animation 1.4s infinite ease-in-out;
    }
    .typing-dot:nth-child(1) { animation-delay: 0s; }
    .typing-dot:nth-child(2) { animation-delay: 0.2s; }
    .typing-dot:nth-child(3) { animation-delay: 0.4s; }
    @keyframes typing-animation {
        0%, 60%, 100% { transform: translateY(0); }
        30% { transform: translateY(-5px); }
    }
    .streaming-response {
        min-height: 20px;
    }
    @media (max-width: 768px) {
        .main .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
        }
        .stSidebar {
            min-width: 200px;
        }
    }
</style>
""", unsafe_allow_html=True)

# --- Session State Management ---
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

if "chat_session" not in st.session_state:
    st.session_state["chat_session"] = model.start_chat(history=[])

if "current_conversation_id" not in st.session_state:
    st.session_state["current_conversation_id"] = datetime.now().strftime("%Y%m%d_%H%M%S")

if "conversations" not in st.session_state:
    st.session_state["conversations"] = {}

if "thinking" not in st.session_state:
    st.session_state["thinking"] = False

if "edited_messages" not in st.session_state:
    st.session_state["edited_messages"] = {}

if "streaming_response" not in st.session_state:
    st.session_state["streaming_response"] = ""

if "mobile_view" not in st.session_state:
    st.session_state["mobile_view"] = False

# Check if mobile view
if st.session_state.get("mobile_view", False) or st.query_params.get("mobile", "false") == "true":
    st.session_state["mobile_view"] = True

# --- Functions ---
def get_gemini_response_streaming(question):
    """Sends a question to the Gemini model and streams the response."""
    try:
        st.session_state.thinking = True
        st.session_state.streaming_response = ""
        
        # Use the chat session to send message and stream response
        response = st.session_state.chat_session.send_message(question, stream=True)
        
        # Process the streaming response
        for chunk in response:
            if chunk.text:
                st.session_state.streaming_response += chunk.text
                yield chunk.text
                
        st.session_state.thinking = False
    except Exception as e:
        st.session_state.thinking = False
        st.error(f"An error occurred while communicating with Gemini: {e}")
        yield None

def save_conversation():
    """Save current conversation to session state conversations"""
    conv_id = st.session_state.current_conversation_id
    # Generate a title from the first user message
    title = "New Conversation"
    for role, text in st.session_state.chat_history:
        if role == "user":
            title = text[:30] + "..." if len(text) > 30 else text
            break
    
    st.session_state.conversations[conv_id] = {
        "title": title,
        "history": st.session_state.chat_history.copy(),
        "timestamp": datetime.now().isoformat()
    }

def load_conversation(conv_id):
    """Load a conversation from session state"""
    if conv_id in st.session_state.conversations:
        st.session_state.current_conversation_id = conv_id
        st.session_state.chat_history = st.session_state.conversations[conv_id]["history"].copy()
        
        # Rebuild the model's chat history
        history_for_model = []
        for role, text in st.session_state.chat_history:
            if role == "user":
                history_for_model.append({"role": "user", "parts": [text]})
            else:
                history_for_model.append({"role": "model", "parts": [text]})
        
        st.session_state.chat_session = model.start_chat(history=history_for_model)
        st.rerun()

def delete_conversation(conv_id):
    """Delete a conversation"""
    if conv_id in st.session_state.conversations:
        del st.session_state.conversations[conv_id]
        # If we deleted the current conversation, create a new one
        if st.session_state.current_conversation_id == conv_id:
            st.session_state.current_conversation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.session_state.chat_history = []
            st.session_state.chat_session = model.start_chat(history=[])
        st.rerun()

def export_conversation():
    """Export conversation as JSON"""
    conversation_data = {
        "metadata": {
            "export_date": datetime.now().isoformat(),
            "model": "gemini-1.5-flash"
        },
        "conversation": st.session_state.chat_history
    }
    return json.dumps(conversation_data)

def import_conversation(uploaded_file):
    """Import conversation from JSON file"""
    try:
        data = json.load(uploaded_file)
        if "conversation" in data:
            # Create a new conversation with imported history
            conv_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.session_state.conversations[conv_id] = {
                "title": f"Imported {datetime.now().strftime('%H:%M')}",
                "history": [(msg[0], msg[1]) for msg in data["conversation"]],
                "timestamp": datetime.now().isoformat()
            }
            load_conversation(conv_id)
            st.success("Conversation imported successfully!")
        else:
            st.error("Invalid conversation file format")
    except Exception as e:
        st.error(f"Error importing conversation: {e}")

def regenerate_response(message_index):
    """Regenerate response from a specific point in conversation"""
    # Truncate history to the selected message
    st.session_state.chat_history = st.session_state.chat_history[:message_index]
    
    # Get the user message that we want to regenerate from
    user_message = st.session_state.chat_history[message_index-1][1]
    
    # Rebuild model history
    history_for_model = []
    for role, text in st.session_state.chat_history:
        if role == "user":
            history_for_model.append({"role": "user", "parts": [text]})
        else:
            history_for_model.append({"role": "model", "parts": [text]})
    
    st.session_state.chat_session = model.start_chat(history=history_for_model)
    
    # Get new response with streaming
    st.session_state.streaming_response = ""
    response_placeholder = st.empty()
    
    try:
        response = st.session_state.chat_session.send_message(user_message, stream=True)
        full_response = ""
        
        for chunk in response:
            if chunk.text:
                full_response += chunk.text
                response_placeholder.markdown(full_response + "▌")
        
        response_placeholder.markdown(full_response)
        st.session_state.chat_history.append(("model", full_response))
        st.rerun()
        
    except Exception as e:
        st.error(f"Error generating response: {e}")

def typing_indicator():
    """Display a typing indicator"""
    with st.chat_message("model"):
        st.markdown(
            '<div class="typing-indicator"><div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div></div>',
            unsafe_allow_html=True
        )

# --- Sidebar ---
with st.sidebar:
    st.header("💬 Conversations")
    
    # Conversation management
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🆕 New", use_container_width=True, help="Start a new conversation"):
            save_conversation()
            st.session_state.current_conversation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.session_state.chat_history = []
            st.session_state.chat_session = model.start_chat(history=[])
            st.session_state.edited_messages = {}
            st.rerun()
    
    with col2:
        if st.button("🗑️ Clear", use_container_width=True, help="Clear current chat"):
            st.session_state.chat_history = []
            st.session_state.chat_session = model.start_chat(history=[])
            st.session_state.edited_messages = {}
            st.rerun()
    
    # Export/Import
    st.subheader("📥 Import/Export")
    export_data = export_conversation()
    st.download_button(
        label="💾 Export Conversation",
        data=export_data,
        file_name=f"conversation_{st.session_state.current_conversation_id}.json",
        mime="application/json",
        use_container_width=True
    )
    
    uploaded_file = st.file_uploader("📤 Import Conversation", type="json", label_visibility="collapsed")
    if uploaded_file is not None:
        import_conversation(uploaded_file)
    
    st.divider()
    
    # Saved conversations list
    if st.session_state.conversations:
        st.subheader("📁 Saved Conversations")
        for conv_id, conv_data in st.session_state.conversations.items():
            is_active = conv_id == st.session_state.current_conversation_id
            active_class = "active" if is_active else ""
            
            col1, col2 = st.columns([4, 1])
            with col1:
                if st.button(
                    f"💬 {conv_data['title']}",
                    key=f"btn_{conv_id}",
                    use_container_width=True,
                    help=f"Last updated: {datetime.fromisoformat(conv_data['timestamp']).strftime('%Y-%m-%d %H:%M')}"
                ):
                    load_conversation(conv_id)
            with col2:
                if st.button("🗑️", key=f"del_{conv_id}", help="Delete this conversation"):
                    delete_conversation(conv_id)
    else:
        st.info("No saved conversations yet. Start chatting to save conversations.")
    
    st.divider()
    st.markdown("**Built with Streamlit and Google Gemini API**")

# --- Main Chat Interface ---
st.title("🤖 Gemini AI Chat Assistant")

# Display chat history with editing capability
chat_container = st.container()

with chat_container:
    for i, (role, text) in enumerate(st.session_state.chat_history):
        # Use a unique key for each message
        message_key = f"msg_{i}"
        
        # Check if this message is being edited
        is_editing = st.session_state.get(f"editing_{message_key}", False)
        
        with st.chat_message(role):
            if role == "user" and not is_editing:
                col1, col2 = st.columns([6, 1])
                with col1:
                    st.markdown(text)
                with col2:
                    if st.button("✏️", key=f"edit_{i}", help="Edit this message"):
                        st.session_state[f"editing_{message_key}"] = True
                        st.session_state[f"edit_text_{message_key}"] = text
                        st.rerun()
            
            elif role == "user" and is_editing:
                edited_text = st.text_area(
                    "Edit your message:",
                    value=st.session_state.get(f"edit_text_{message_key}", text),
                    key=f"textarea_{i}",
                    label_visibility="collapsed"
                )
                
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("💾 Save", key=f"save_{i}", use_container_width=True):
                        st.session_state.chat_history[i] = (role, edited_text)
                        st.session_state[f"editing_{message_key}"] = False
                        st.rerun()
                with col2:
                    if st.button("❌ Cancel", key=f"cancel_{i}", use_container_width=True):
                        st.session_state[f"editing_{message_key}"] = False
                        st.rerun()
            
            else:  # Model messages
                st.markdown(text)
                if st.button("🔄", key=f"regen_{i}", help="Regenerate response from here"):
                    regenerate_response(i)

# Show typing indicator when thinking but not yet streaming
if st.session_state.thinking and not st.session_state.streaming_response:
    typing_indicator()

# Show streaming response if available
if st.session_state.streaming_response:
    with st.chat_message("model"):
        st.markdown(st.session_state.streaming_response + "▌")

# --- User Input ---
# Use a form for better mobile experience
with st.form(key="chat_input_form", clear_on_submit=True):
    col1, col2 = st.columns([6, 1])
    with col1:
        prompt = st.text_input(
            "Ask Gemini anything...", 
            key="user_input",
            label_visibility="collapsed",
            placeholder="Type your message here..."
        )
    with col2:
        submitted = st.form_submit_button("Send", use_container_width=True)

if submitted and prompt:
    # Add user message to history and display it immediately
    st.session_state.chat_history.append(("user", prompt))
    
    # Create a placeholder for the streaming response
    response_placeholder = st.empty()
    
    # Get Gemini's response with streaming
    full_response = ""
    try:
        response = st.session_state.chat_session.send_message(prompt, stream=True)
        
        # Display the response as it streams
        with response_placeholder.chat_message("model"):
            response_container = st.empty()
            for chunk in response:
                if chunk.text:
                    full_response += chunk.text
                    response_container.markdown(full_response + "▌")
            
            # Finalize the response
            response_container.markdown(full_response)
        
        # Add the complete response to history
        st.session_state.chat_history.append(("model", full_response))
        
        # Auto-save conversation after each exchange
        save_conversation()
        
    except Exception as e:
        st.error(f"Error generating response: {e}")
    
    # Clear the streaming state
    st.session_state.streaming_response = ""
    st.session_state.thinking = False
    
    # Rerun to update the UI
    st.rerun()

# Mobile responsiveness
if st.session_state.mobile_view:
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-bottom: 80px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )