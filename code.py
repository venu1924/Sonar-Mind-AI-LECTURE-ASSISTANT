import numpy as np
import tempfile
import soundfile as sf
import gradio as gr
import json
import random
import os
import logging
from google.api_core.exceptions import GoogleAPIError, NotFound, PermissionDenied
from google import genai
from google.genai import types


from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.output_parsers import JsonOutputParser
from langchain.chains.combine_documents import create_stuff_documents_chain


os.makedirs("chroma_db", exist_ok=True)
persist_directory = "chroma_db"

#Hugging face environment secret 
API_KEY = os.environ.get("GOOGLE_API_KEY")
client = genai.Client(api_key=API_KEY)

# ------------- Global State -------------
full_transcript = []
lecture_index = []
vector_db = None
rag_chain = None
current_correct_answer = ""
# ------------- Flashcards Global State -------------
flashcard_state = None
# ------------- Mind Map Global State -------------
mindmap_state = None

# ------------- Transcript State Management -------------
def get_full_transcript_text():
    return " ".join(full_transcript)

def clear_transcript_data():
    global full_transcript
    full_transcript = []
    print("Transcript data cleared.")
    return ""

# ------------- Gemini STT Function -------------
def transcribe_audio_chunk(audio_path):
    try:
        client = genai.Client(api_key=API_KEY)
        uploaded_file = client.files.upload(file=audio_path)
        print(f"✅ File uploaded. URI: {uploaded_file.uri}, Name: {uploaded_file.name}")

        prompt = (
            "Please perform speech-to-text transcription for the provided audio file. "
            "Output the transcribed text followed by the key points as a numbered list. "
            "Do not use any JSON formatting—just return plain text."
        )

        print("🚀 Sending transcription request to Gemini...")
        response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=[prompt, uploaded_file]
        )

        if not response.candidates:
            block_reason = response.prompt_feedback.block_reason if response.prompt_feedback else "Unknown"
            return f"Transcription failed. Block Reason: {block_reason}"

        candidate = response.candidates[0]
        if hasattr(candidate.content, 'parts') and candidate.content.parts:
            transcript = candidate.content.parts[0].text
            print("✅ Transcription successful.")
            return transcript
        else:
            return "Error: Failed to parse transcription response."

    except PermissionDenied as e:
        return f"❌ Permission Denied: {e.message}"
    except NotFound as e:
        return f"❌ Resource Not Found: {e.message}"
    except GoogleAPIError as e:
        return f"❌ API Error: {e.message}"
    except Exception as e:
        return f"❌ Unexpected Error: {str(e)}"

# ------------- Formatting the Output -------------
def format_transcription_result(result_text):
    return result_text

# ------------- Gradio Transcription Handler -------------
def handle_transcription_request(audio_file):
    if audio_file is None:
        return "", get_full_transcript_text(), gr.update(value=None), "Transcription not initiated.", "Input declined. No audio file provided."

    transcript_text = transcribe_audio_chunk(audio_file)
    formatted_chunk = format_transcription_result(transcript_text)
    full_transcript.append(formatted_chunk)

    return (
        formatted_chunk,
        get_full_transcript_text(),
        gr.update(value=None),
        "Transcription successful.",
        "Input accepted. Audio file is being processed."
    )

def handle_clear_transcript():
    clear_transcript_data()
    return "", "Transcript cleared."



# ------------- Chunking, Embedding, Vector DB & RAG -------------

def chunk_transcript(text, chunk_size: int = 800, overlap_size: int = 150):
    # Optionally, you could call: text = correct_transcript_errors(text)
    document = [Document(page_content=text)]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap_size
    )
    chunks = splitter.split_documents(documents=document)
    print(f"File split into {len(chunks)} chunks.")
    return chunks

# ------------- Chunking, Embedding, Vector DB & RAG -------------

import asyncio

def create_vector_db(text_chunks, collection_name="transcription-rag"):
    global vector_db
    try:
        # Ensure we have an event loop in the current thread
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=API_KEY
        )

        vector_db = Chroma.from_documents(
            documents=text_chunks,
            embedding=embeddings,
            collection_name=collection_name,
             persist_directory=persist_directory  # Ephemeral persist directory
        )
        print(f"✅ Vector DB created with collection_name: {collection_name}")
        return vector_db

    except Exception as e:
        raise Exception(f"Error creating vector DB: {str(e)}")


def setup_rag_chain(vector_db):
    if not vector_db:
        raise ValueError("Vector DB not initialized!")

    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.1,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            google_api_key=API_KEY
        )

        # Few-shot query rewriting prompt
        query_prompt = PromptTemplate.from_template("""
            You are an AI assistant that helps rephrase queries.

            Example 1:
            Original Question: Who is Master Sito?
            Alternative Queries:
              1. According to the transcript, what is Master Sito's role?
              2. What does the transcript state about Master Sito?
              3. How is Master Sito described in the lecture?

            Example 2:
            Original Question: Who is Master Sito?
            Even if the transcript contains a minor typo (e.g., 'Master Ceto'),
            assume the intended name is Master Sito.

            Now, given the original question: {question}
            Generate three alternative queries:
        """)

        retriever = MultiQueryRetriever.from_llm(
            retriever=vector_db.as_retriever(search_kwargs={"k": 4}),
            llm=llm,
            prompt=query_prompt
        )

        # Main prompt for answering with grounding and few-shot examples
        main_template = """
            You are an educational assistant. Answer the user's question based on the transcript context provided.
            Try to provide a suitable answer if the Answer is not directly found in the transcript.
            Disregard minor transcription errors (for example, if the transcript has "Master Ceto" but context indicates it should be "Master Sito").
            If the answer is explicitly stated, provide it exactly.

            Few-shot examples:
            ---------------------
            Transcript Example 1:
            "Master Sito said: 'Face life with humor.'"
            Q: What did Master Sito say about life?
            A: Face life with humor.
            ---------------------
            Transcript Example 2:
            "According to the lecture, Master Sito is a monk living in seclusion."
            Q: Who is Master Sito?
            A: He is a monk.
            ---------------------
            Now, using the transcript below:
            Transcript:
            {context}

            Question: {question}
            Answer:
        """

        prompt = ChatPromptTemplate.from_template(template=main_template)

        chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        print("RAG chain setup complete!")
        return chain

    except Exception as e:
        raise Exception(f"Error setting up RAG chain: {str(e)}")

def handle_indexing_request(transcript_text):
    global vector_db, rag_chain
    if not transcript_text or len(transcript_text.strip()) == 0:
        return "⚠️ Transcript is empty. Please transcribe or paste something first."
    try:
        chunks = chunk_transcript(transcript_text)
        vector_db = create_vector_db(chunks)
        rag_chain = setup_rag_chain(vector_db)
        return f"✅ Indexing complete. {len(chunks)} chunks indexed."
    except Exception as e:
        return f"❌ Indexing failed: {str(e)}"

def query(chain, question: str):
    if not chain:
        print("RAG chain not initialized!")
    try:
        return chain.invoke(question)
    except Exception as e:
        raise Exception(f"Error processing query: {str(e)}")

def answer_query_using_rag(user_query):
    global rag_chain
    if not rag_chain:
        return "⚠️ Please index the transcript first."
    try:
        result = query(rag_chain, user_query)
        return f"💬 {result}"
    except Exception as e:
        return f"❌ Error: {str(e)}"

#-------------Quiz Generation with few shot prompting---------------------------------------------
def setup_quiz_chain():
    try:
        llm_quiz = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.1,
            # Consider setting a reasonable max_tokens limit, e.g., max_tokens=1024
            max_tokens=None,
            # Consider setting an explicit timeout, e.g., timeout=120
            timeout=None,
            max_retries=2,
            google_api_key=API_KEY
        )

        quiz_template = """
            You are an educational assistant. Your task is to generate 5 multiple-choice quiz questions based only on the transcript provided below.
            Make sure that the questions are atleast somewhat challenging and not too obvious.
            Please return the output strictly as valid JSON. Do not include any introductory text or markdown formatting around the JSON object.
            The JSON should be a list containing 5 objects, each following this format:

            {{
              "question": "Your quiz question here.",
              "options": ["Option A", "Option B", "Option C", "Option D"],
              "answer": "The correct option (must exactly match one of the options)"
            }}

            Transcript:
            {transcript}

            JSON Output:
        """ # Added "JSON Output:" hint and refined instructions slightly

        quiz_prompt = PromptTemplate.from_template(quiz_template)
        # For standard JSON:
        parser = JsonOutputParser()

        # Update the chain to use the JsonOutputParser
        chain = (
            {"transcript": RunnablePassthrough()}
            | quiz_prompt
            | llm_quiz
            | parser # <-- Use JsonOutputParser instead of StrOutputParser
        )
        print("Quiz chain setup complete!")
        return chain

    except Exception as e:
        raise Exception(f"Error setting up Quiz chain: {str(e)}")


# --- Global Quiz State ---
quiz_state = None

# --- Function to Generate Quiz ---
def generate_quiz(transcript: str):
    global quiz_state
    if not transcript or transcript.strip() == "":
        return "⚠️ Please provide a transcript.", [], "No quiz generated."
    try:
        chain = setup_quiz_chain()
        output = chain.invoke({"transcript": transcript})
        print("DEBUG - Chain output:", output)
        quiz_data = output  # Already parsed JSON from JsonOutputParser.
    except Exception as e:
        return f"Quiz generation failed: {str(e)}", [], "Error occurred."
    if not quiz_data or len(quiz_data) == 0:
        return "⚠️ No quiz questions returned by the model.", [], ""

    # Initialize quiz state with an additional 'answered' flag.
    quiz_state = {
    "questions": quiz_data,
    "current_index": 0,
    "score": 0,
    "streak": 0,            # New: Track consecutive correct answers.
    "answered": False       # New: Flag to indicate if the current question is answered.
}

    first_question = quiz_data[0]
    return first_question["question"], first_question["options"], ""

# --- Function to Evaluate Answer (without advancing to next question) ---
def select_answer(index: int):
    global quiz_state
    if not quiz_state or "questions" not in quiz_state:
        return "No quiz generated. Please generate a quiz first.", "N/A", "N/A", "N/A", "N/A", "⚠️", "Score: 0 | Streak: 0"

    # Prevent re-answering if the question was already answered.
    if quiz_state.get("answered", False):
        current_question = quiz_state["questions"][quiz_state["current_index"]]
        options = current_question.get("options", [])
        btn_labels = [options[i] if i < len(options) else "N/A" for i in range(4)]
        return (current_question["question"], btn_labels[0], btn_labels[1], btn_labels[2], btn_labels[3],
                "You have already answered. Click 'Next Question' to continue.",
                f"Score: {quiz_state.get('score', 0)} | Streak: {quiz_state.get('streak', 0)}")

    current_question = quiz_state["questions"][quiz_state["current_index"]]
    options = current_question.get("options", [])
    if index >= len(options):
        return "Invalid option selected.", "N/A", "N/A", "N/A", "N/A", "Error", f"Score: {quiz_state.get('score', 0)} | Streak: {quiz_state.get('streak', 0)}"

    selected_option = options[index]

    # Check answer and update score and streak.
    if selected_option == current_question["answer"]:
        feedback = "Correct!"
        quiz_state["score"] += 1
        quiz_state["streak"] += 1
    else:
        feedback = f"Incorrect. The correct answer was: {current_question['answer']}."
        quiz_state["streak"] = 0

    quiz_state["answered"] = True  # Mark the question as answered.
    btn_labels = [options[i] if i < len(options) else "N/A" for i in range(4)]
    score_text = f"Score: {quiz_state['score']} | Streak: {quiz_state['streak']}"
    return (current_question["question"], btn_labels[0], btn_labels[1], btn_labels[2], btn_labels[3],
            feedback, score_text)

# --- Function to Advance to the Next Question ---
def advance_to_next_question():
    global quiz_state
    if not quiz_state or "questions" not in quiz_state:
        return "No quiz generated. Please generate a quiz first.", "N/A", "N/A", "N/A", "N/A", "⚠️", "Score: 0 | Streak: 0"

    if not quiz_state.get("answered", False):
        return "Please select an answer before proceeding.", "N/A", "N/A", "N/A", "N/A", "⚠️", f"Score: {quiz_state['score']} | Streak: {quiz_state['streak']}"

    quiz_state["current_index"] += 1
    quiz_state["answered"] = False  # Reset the answered flag.
    if quiz_state["current_index"] < len(quiz_state["questions"]):
        next_q = quiz_state["questions"][quiz_state["current_index"]]
        options = next_q.get("options", [])
        btn_labels = [options[i] if i < len(options) else "N/A" for i in range(4)]
        return (next_q["question"], btn_labels[0], btn_labels[1], btn_labels[2], btn_labels[3],
                "", f"Score: {quiz_state['score']} | Streak: {quiz_state['streak']}")
    else:
        score = quiz_state["score"]
        total = len(quiz_state["questions"])
        percentage = round((score / total) * 100)
        color = "red" if percentage < 60 else "green"
        # Display final score with some HTML styling.
        percent_display = f"<span style='color:{color}; font-weight:bold;'>{percentage}%</span>"
        final_msg = f"Quiz complete! Your final score is {score} out of {total}: {percent_display}."
        quiz_state = None
        return final_msg, "", "", "", "", "", ""


# --- Combined function to update quiz question & button labels on generation ---
def generate_quiz_and_buttons(transcript: str):
    question, options, feedback = generate_quiz(transcript)
    btn_labels = ["N/A", "N/A", "N/A", "N/A"]
    if isinstance(options, list):
        for i in range(min(len(options), 4)):
            btn_labels[i] = options[i]
    score_text = "Score: 0 | Streak: 0"
    return question, btn_labels[0], btn_labels[1], btn_labels[2], btn_labels[3], feedback, score_text

def select_answer_and_update(index: int):
    # (Call our select_answer function.)
    return select_answer(index)

def load_transcript(full_text):
    # For now, simply return the same text.
    # Adjust this function based on your intended behavior.
    return full_text

def clear_transcript():
    # This dummy implementation clears the transcript and returns a cleared status message.
    return "", "Transcript cleared."

def handle_query_request(user_query):
    if not user_query or not user_query.strip():
        return "⚠️ Please enter a valid question about the lecture."

    # Hypothetical function that uses your indexed transcript + LLM:
    return answer_query_using_rag(user_query)

# ------------- FLASHCARDS FEATURE IMPLEMENTATION -------------
def setup_flashcard_chain():
    """Set up the chain for generating flashcards."""
    try:
        llm_flashcard = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.1,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            google_api_key=API_KEY
        )
        flashcard_template = """
            You are an educational assistant. Your task is to generate 5 flashcards based on the transcript provided below.
            Create flashcards that cover key concepts, definitions, important facts, and main ideas from the content.
            Please return the output strictly as valid JSON. Do not include any introductory text or markdown formatting around the JSON object.
            The JSON should be a list containing 5 objects, each following this format:
            {{
              "question": "What is [concept/term]?",
              "answer": "Clear, concise answer explaining the concept or term"
            }}
            Guidelines for creating flashcards:
            - Focus on key concepts, definitions, and important facts
            - Make questions clear and specific
            - Keep answers concise but complete
            - Cover different aspects of the content
            - Ensure questions test understanding, not just memorization
            Transcript:
            {transcript}
            JSON Output:
        """
        flashcard_prompt = PromptTemplate.from_template(flashcard_template)
        parser = JsonOutputParser()
        chain = (
            {"transcript": RunnablePassthrough()}
            | flashcard_prompt
            | llm_flashcard
            | parser
        )
        print("Flashcard chain setup complete!")
        return chain
    except Exception as e:
        raise Exception(f"Error setting up Flashcard chain: {str(e)}")

def generate_flashcards(transcript: str):
    """Generate flashcards from the transcript."""
    global flashcard_state
    if not transcript or transcript.strip() == "":
        return "⚠️ Please provide a transcript.", "", "", "No flashcards generated.", "0/0"
    try:
        chain = setup_flashcard_chain()
        output = chain.invoke({"transcript": transcript})
        print("DEBUG - Flashcard output:", output)
        flashcard_data = output
    except Exception as e:
        return f"Flashcard generation failed: {str(e)}", "", "", "Error occurred.", "0/0"
    if not flashcard_data or len(flashcard_data) == 0:
        return "⚠️ No flashcards returned by the model.", "", "", "Error occurred.", "0/0"
    # Initialize flashcard state
    flashcard_state = {
        "cards": flashcard_data,
        "current_index": 0,
        "known_cards": set(),
        "unknown_cards": set(),
        "show_answer": False
    }
    first_card = flashcard_data[0]
    progress = f"{flashcard_state['current_index'] + 1}/{len(flashcard_data)}"
    return (
        first_card["question"],
        "",  # Answer initially hidden
        "Flashcards generated successfully! Click 'Show Answer' to reveal the answer.",
        progress,
        "Show Answer"  # Button text
    )

def toggle_flashcard_answer():
    """Toggle showing/hiding the flashcard answer."""
    global flashcard_state
    if not flashcard_state or "cards" not in flashcard_state:
        return "No flashcards generated.", "", "Generate flashcards first.", "0/0", "Show Answer"
    current_card = flashcard_state["cards"][flashcard_state["current_index"]]
    if flashcard_state["show_answer"]:
        # Currently showing answer, hide it
        flashcard_state["show_answer"] = False
        return (
            current_card["question"],
            "",
            "Answer hidden. Click 'Show Answer' to reveal.",
            f"{flashcard_state['current_index'] + 1}/{len(flashcard_state['cards'])}",
            "Show Answer"
        )
    else:
        # Currently hiding answer, show it
        flashcard_state["show_answer"] = True
        return (
            current_card["question"],
            current_card["answer"],
            "How well did you know this? Mark as Known or Unknown.",
            f"{flashcard_state['current_index'] + 1}/{len(flashcard_state['cards'])}",
            "Hide Answer"
        )

def mark_card_known():
    """Mark the current card as known and move to next."""
    global flashcard_state
    if not flashcard_state or "cards" not in flashcard_state:
        return "No flashcards generated.", "", "Generate flashcards first.", "0/0", "Show Answer"
    # Mark current card as known
    flashcard_state["known_cards"].add(flashcard_state["current_index"])
    flashcard_state["unknown_cards"].discard(flashcard_state["current_index"])
    return advance_flashcard()

def mark_card_unknown():
    """Mark the current card as unknown and move to next."""
    global flashcard_state
    if not flashcard_state or "cards" not in flashcard_state:
        return "No flashcards generated.", "", "Generate flashcards first.", "0/0", "Show Answer"
    # Mark current card as unknown
    flashcard_state["unknown_cards"].add(flashcard_state["current_index"])
    flashcard_state["known_cards"].discard(flashcard_state["current_index"])
    return advance_flashcard()

def advance_flashcard():
    """Move to the next flashcard."""
    global flashcard_state
    if not flashcard_state or "cards" not in flashcard_state:
        return "No flashcards generated.", "", "Generate flashcards first.", "0/0", "Show Answer"
    # Move to next card
    flashcard_state["current_index"] += 1
    flashcard_state["show_answer"] = False
    if flashcard_state["current_index"] >= len(flashcard_state["cards"]):
        # End of flashcards - show summary
        known_count = len(flashcard_state["known_cards"])
        unknown_count = len(flashcard_state["unknown_cards"])
        total_cards = len(flashcard_state["cards"])
        summary = f"""
        🎉 **Flashcard Session Complete!**
        **Statistics:**
        - Total Cards: {total_cards}
        - Known: {known_count}
        - Unknown: {unknown_count}
        - Not Reviewed: {total_cards - known_count - unknown_count}
        **Performance:** {(known_count/total_cards)*100:.1f}% mastery
        """
        return (
            summary,
            "",
            "Great job! Generate new flashcards to continue studying.",
            f"{total_cards}/{total_cards}",
            "Show Answer"
        )
    else:
        # Show next card
        next_card = flashcard_state["cards"][flashcard_state["current_index"]]
        progress = f"{flashcard_state['current_index'] + 1}/{len(flashcard_state['cards'])}"
        return (
            next_card["question"],
            "",
            "New card! Click 'Show Answer' to reveal the answer.",
            progress,
            "Show Answer"
        )

def previous_flashcard():
    """Move to the previous flashcard."""
    global flashcard_state
    if not flashcard_state or "cards" not in flashcard_state:
        return "No flashcards generated.", "", "Generate flashcards first.", "0/0", "Show Answer"
    if flashcard_state["current_index"] > 0:
        flashcard_state["current_index"] -= 1
        flashcard_state["show_answer"] = False
        prev_card = flashcard_state["cards"][flashcard_state["current_index"]]
        progress = f"{flashcard_state['current_index'] + 1}/{len(flashcard_state['cards'])}"
        return (
            prev_card["question"],
            "",
            "Previous card loaded. Click 'Show Answer' to reveal the answer.",
            progress,
            "Show Answer"
        )
    else:
        # Already at first card
        current_card = flashcard_state["cards"][flashcard_state["current_index"]]
        progress = f"{flashcard_state['current_index'] + 1}/{len(flashcard_state['cards'])}"
        answer = current_card["answer"] if flashcard_state["show_answer"] else ""
        button_text = "Hide Answer" if flashcard_state["show_answer"] else "Show Answer"
        return (
            current_card["question"],
            answer,
            "Already at the first card.",
            progress,
            button_text
        )

# ------------- END FLASHCARDS FEATURE -------------

# ------------- OVERLAP-PROOF MIND MAP FEATURE IMPLEMENTATION -------------

import math

def setup_mindmap_chain():
    """Set up the chain for generating simple mind map data."""
    try:
        llm_mindmap = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.1,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            google_api_key=API_KEY
        )
        mindmap_template = """
            You are an educational assistant. Create a comprehensive mind map with one central topic and multiple main branches.
            
            Please return the output strictly as valid JSON. Do not include any introductory text or markdown formatting.
            The JSON should follow this structure:
            {{
              "central_topic": "Main topic of the transcript (max 4 words)",
              "branches": [
                {{
                  "title": "Branch 1 Title (max 4 words)",
                  "description": "Brief description (max 20 words)"
                }},
                {{
                  "title": "Branch 2 Title (max 4 words)", 
                  "description": "Brief description (max 20 words)"
                }},
                // Add more branches as needed (4-12 branches recommended)
              ]
            }}
            Guidelines:
            - Create ONE central topic that summarizes the entire transcript
            - Extract 4-12 main branches from the transcript
            - Keep branch titles very short (4 words maximum)  
            - Keep descriptions brief but informative (max 20 words)
            - Focus on the most important concepts from the transcript
            - No sub-branches or nested structures
            - Ensure comprehensive coverage of the topic
            
            Transcript:
            {transcript}
            JSON Output:
        """
        mindmap_prompt = PromptTemplate.from_template(mindmap_template)
        parser = JsonOutputParser()
        chain = (
            {"transcript": RunnablePassthrough()}
            | mindmap_prompt
            | llm_mindmap
            | parser
        )
        print("Overlap-proof mind map chain setup complete!")
        return chain
    except Exception as e:
        raise Exception(f"Error setting up Mind Map chain: {str(e)}")

def calculate_safe_positioning(num_branches):
    """Calculate positioning that guarantees no overlapping."""
    
    # Branch dimensions
    branch_width = 180
    branch_height = 80
    
    # Minimum safe distance between branch centers (includes margin)
    min_distance_between_branches = branch_width + 40
    
    # Calculate minimum radius needed to prevent overlap
    circumference_needed = num_branches * min_distance_between_branches
    min_radius = circumference_needed / (2 * math.pi)
    
    # Add safety margin and ensure reasonable minimum
    safe_radius = max(min_radius + 50, 200)
    
    # Calculate container size to fit everything
    container_height = max(700, (safe_radius + branch_height + 100) * 2)
    
    return safe_radius, container_height

def generate_mindmap_html(mindmap_data):
    """Generate HTML with GUARANTEED no overlapping - mathematically proven safe."""
    
    central_topic = mindmap_data.get("central_topic", "Mind Map")
    branches = mindmap_data.get("branches", [])
    
    num_branches = len(branches)
    if num_branches == 0:
        return "<div>No branches to display</div>"
    
    # Calculate safe positioning to prevent overlaps
    radius, container_height = calculate_safe_positioning(num_branches)
    center_x, center_y = container_height // 2, container_height // 2
    central_node_radius = 90
    
    # Generate branches HTML with overlap-proof positioning
    branches_html = ""
    colors = ["#e8c5a0", "#d4a574", "#f5deb3", "#caa44d", "#e6c85d", "#dac78e", "#b8860b", "#daa520", "#f0e68c", "#bdb76b"]
    
    for i, branch in enumerate(branches):
        color = colors[i % len(colors)]
        
        # Calculate angle for this branch (perfectly distributed)
        angle = (2 * math.pi * i) / num_branches
        
        # Calculate branch position using safe radius
        branch_x = center_x + (radius * math.cos(angle))
        branch_y = center_y + (radius * math.sin(angle))
        
        # Calculate connector length (from center edge to branch edge)
        connector_length = radius - central_node_radius
        
        # Calculate rotation angle in degrees
        rotation_deg = math.degrees(angle)
        
        branches_html += f"""
        <div class="branch-container" style="
            position: absolute;
            left: {branch_x - 90}px;
            top: {branch_y - 40}px;
        ">
            <div class="branch-connector" style="
                position: absolute;
                width: {connector_length}px;
                height: 4px;
                background: linear-gradient(to left, #caa44d, transparent);
                transform-origin: right center;
                transform: rotate({rotation_deg}deg);
                right: 90px;
                top: 40px;
                z-index: 25;
                border-radius: 2px;
            "></div>
            <div class="branch-box" style="background-color: {color};">
                <div class="branch-title">{branch.get('title', 'Branch')}</div>
                <div class="branch-description">{branch.get('description', 'Description')}</div>
            </div>
        </div>
        """
    
    complete_html = f"""
    <div class="overlap-proof-mindmap-container">
        <style>
            .overlap-proof-mindmap-container {{
                position: relative;
                width: 100%;
                height: {container_height}px;
                max-height: 90vh;
                background-color: #1a1a1a;
                border: 2px solid #caa44d;
                border-radius: 12px;
                font-family: 'Raleway', sans-serif;
                overflow: auto;
                overflow-x: hidden;
            }}
            
            .central-topic {{
                position: absolute;
                top: {center_y}px;
                left: {center_x}px;
                transform: translate(-50%, -50%);
                background: linear-gradient(135deg, #ffd700, #ffed4e);
                color: #1a1a1a;
                font-family: 'Playfair Display', serif;
                font-size: 18px;
                font-weight: 700;
                padding: 20px 30px;
                border-radius: 20px;
                text-align: center;
                box-shadow: 0 4px 15px rgba(255,215,0,0.4);
                border: 3px solid #ffd700;
                z-index: 100;
                max-width: 180px;
                min-width: 160px;
                width: auto;
            }}
            
            .branch-container {{
                z-index: 50;
            }}
            
            .branch-box {{
                padding: 12px 16px;
                border-radius: 12px;
                border: 2px solid #8b7355;
                box-shadow: 0 3px 10px rgba(0,0,0,0.3);
                width: 180px;
                min-height: 70px;
                z-index: 50;
                position: relative;
                box-sizing: border-box;
            }}
            
            .branch-title {{
                font-family: 'Playfair Display', serif;
                font-size: 15px;
                font-weight: 600;
                color: #2c2c2c;
                margin-bottom: 6px;
                text-align: center;
            }}
            
            .branch-description {{
                font-size: 12px;
                color: #444;
                line-height: 1.3;
                text-align: center;
            }}
            
            /* Smooth hover effects */
            .branch-box:hover {{
                transform: translateY(-2px) scale(1.02);
                box-shadow: 0 6px 20px rgba(0,0,0,0.5);
                transition: all 0.3s ease;
            }}
            
            .central-topic:hover {{
                transform: translate(-50%, -50%) scale(1.05);
                box-shadow: 0 6px 20px rgba(255,215,0,0.6);
                transition: all 0.3s ease;
            }}
            
            /* Mobile responsiveness - stacks vertically */
            @media (max-width: 768px) {{
                .overlap-proof-mindmap-container {{
                    height: auto !important;
                    max-height: none !important;
                    padding: 20px;
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                }}
                
                .branch-container {{
                    position: relative !important;
                    left: auto !important;
                    top: auto !important;
                    margin: 15px 0;
                    display: block;
                }}
                
                .central-topic {{
                    position: relative !important;
                    top: auto !important;
                    left: auto !important;
                    transform: none !important;
                    margin: 20px 0;
                    display: block;
                    order: -1;
                }}
                
                .branch-connector {{
                    display: none !important;
                }}
                
                .branch-box {{
                    margin: 0 auto;
                    width: 280px;
                }}
            }}
        </style>
        
        <div class="central-topic">{central_topic}</div>
        {branches_html}
    </div>
    """
    
    return complete_html

def generate_mindmap(transcript: str):
    """Generate an overlap-proof mind map with perfect spacing."""
    global mindmap_state
    if not transcript or transcript.strip() == "":
        return "⚠️ Please provide a transcript.", "Generate a mind map to visualize the content structure."
    
    try:
        chain = setup_mindmap_chain()
        output = chain.invoke({"transcript": transcript})
        print("DEBUG - Overlap-proof Mind Map output:", output)
        mindmap_data = output
    except Exception as e:
        return f"Mind map generation failed: {str(e)}", "Error occurred during generation."
    
    if not mindmap_data:
        return "⚠️ No mind map data returned by the model.", "Error occurred during generation."
    
    # Store the mind map data
    mindmap_state = {
        "data": mindmap_data,
        "generated": True
    }
    
    # Generate HTML visualization
    try:
        mindmap_html = generate_mindmap_html(mindmap_data)
        num_branches = len(mindmap_data.get('branches', []))
        return mindmap_html, f"✅ Overlap-proof mind map generated with {num_branches} branches - ZERO overlapping guaranteed!"
    except Exception as e:
        return f"Mind map visualization failed: {str(e)}", "Error occurred during visualization."

# ------------- END OVERLAP-PROOF MIND MAP FEATURE -------------

# ------------------ Gradio Interface with Custom Golden Theme ------------------
with gr.Blocks(
    theme="d8ahazard/material_design_rd",
    css="""
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Raleway:wght@400;500&display=swap');
    /* Universal font styles with Golden Theme */
    body,
    .gradio-container,
    .gr-button,
    .gr-markdown,
    .gr-textbox,
    h1, h2, h3, h4, p {
      font-family: 'Raleway', sans-serif !important;
      color: #f5deb3 !important;
      letter-spacing: 0.05em;
      line-height: 1.6;
      background-color: #1a1a1a !important;
      margin: 0;
      padding: 0;
    }
    /* Accent color definition for buttons and highlights */
    .accent-bg {
      background: linear-gradient(135deg, #caa44d, #e6c85d) !important;
      font-family: 'Playfair Display', serif !important;
      color: #1a1a1a !important;
      font-weight: 700;
      border-radius: 6px;
      box-shadow: 0 0 8px rgba(202,164,77,0.7);
      transition: all 0.3s ease-in-out;
    }
    .accent-bg:hover {
      background: linear-gradient(135deg, #e6c85d, #f5e08a) !important;
      box-shadow: 0 0 12px rgba(255,215,0,0.9);
    }
    /* Elegant heading style */
    .golden-heading {
      font-family: 'Playfair Display', serif !important;
      letter-spacing: 0.1em;
      font-size: 30px;
      color: #ffd700 !important;
      text-shadow: 0 0 6px rgba(255,215,0,0.8);
    }
    /* Smooth typewriter effect for header */
    .typewriter {
      overflow: hidden;
      border-right: .15em solid #ffd700;
      white-space: nowrap;
      animation: typing 2.5s steps(30, end), blink-caret 0.75s step-end infinite;
      width: fit-content;
      font-weight: 700;
      line-height: 1.8;
    }
    @keyframes typing {
      from { width: 0; }
      to { width: 100%; }
    }
    @keyframes blink-caret {
      from, to { border-color: transparent; }
      50% { border-color: #ffd700; }
    }
    /* Dark gold textboxes */
    .gr-textbox, .gr-textbox textarea, .gr-textbox input {
      background-color: #262626 !important;
      color: #f5deb3 !important;
      border: 1px solid #caa44d !important;
      border-radius: 6px;
      padding: 4px 8px;
    }
    ::placeholder {
      color: #d4af37 !important;
      opacity: 0.8;
    }
    /* Header spacing */
    #header {
      margin-bottom: 16px;
    }
    .tab-content {
      padding: 16px;
    }
    /* Gold scoreboard */
    #quiz-scoreboard {
      border: 2px solid #ffd700;
      padding: 8px;
      margin-bottom: 8px;
      font-family: 'Playfair Display', serif;
      color: #ffd700;
      background-color: #1a1a1a;
      text-align: right;
    }
    /* Golden panel for prompts/feedback */
    .golden-panel {
      border: 2px solid #caa44d;
      background-color: #111;
      padding: 8px;
      margin-bottom: 8px;
      font-family: 'Raleway', sans-serif;
      color: #f5deb3 !important;
      text-align: center;
      text-shadow: 0 0 4px rgba(202,164,77,0.7);
    }
    /* Flashcard specific styling */
    .flashcard-question {
      border: 2px solid #ffd700;
      background-color: #1a1a1a;
      padding: 16px;
      margin-bottom: 8px;
      font-family: 'Playfair Display', serif;
      color: #ffd700 !important;
      text-align: center;
      font-size: 18px;
      min-height: 100px;
      display: flex;
      align-items: center;
      justify-content: center;
      border-radius: 8px;
    }
    .flashcard-answer {
      border: 2px solid #caa44d;
      background-color: #111;
      padding: 16px;
      margin-bottom: 8px;
      font-family: 'Raleway', sans-serif;
      color: #f5deb3 !important;
      text-align: center;
      font-size: 16px;
      min-height: 80px;
      display: flex;
      align-items: center;
      justify-content: center;
      border-radius: 8px;
    }
    .flashcard-progress {
      border: 1px solid #caa44d;
      background-color: #1a1a1a;
      padding: 8px;
      margin-bottom: 8px;
      font-family: 'Playfair Display', serif;
      color: #ffd700;
      text-align: center;
      font-weight: bold;
    }
    /* Mind Map specific styling - simplified */
    .mindmap-display {
      border: 2px solid #caa44d;
      background-color: #1a1a1a;
      padding: 16px;
      margin-bottom: 8px;
      border-radius: 8px;
      min-height: 500px;
      overflow: auto;
    }
    /* Tab label styles */
    .gradio-container .tabs button {
      font-family: 'Playfair Display', serif !important;
      color: #f5deb3 !important;
      background-color: transparent !important;
      border: none !important;
    }
    .gradio-container .tabs button:hover {
      background-color: #333 !important;
      color: #ffd700 !important;
    }
    .gradio-container .tabs button.selected {
      color: #ffd700 !important;
      text-shadow: 0 0 4px rgba(255,215,0,0.8);
    }
    /* Hide audio file icon */
    .gradio-audio .file-drop svg {
        display: none !important;
    }
    """
) as app:
    gr.Markdown('<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Raleway:wght@400;500&display=swap" rel="stylesheet">')
    with gr.Row():
         with gr.Column(scale=1):
            gr.Markdown(
                """
                <h2 class="golden-heading typewriter" style="margin: 0;">
                    SonarMind 
                </h2>
                <p style="margin: 4px 0 0 0; font-size: 14px; color: #f5deb3;">
                    Echoes of Knowledge, Made Clear
                </p>
                """,
                elem_id="header"
            )
    
    # Tab 1
    with gr.Tab("🎙️ Transcription & Indexing") as tab1:
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("<h3 style='color:#ffd700;'>Transcription Input</h3>")
                audio_input = gr.Audio(type="filepath", show_label=False)
                transcribe_button = gr.Button("Transcribe Chunk", elem_classes="accent-bg")
                transcription_input_status_textbox = gr.Textbox(label="Transcription Input Status", lines=1, interactive=False)
                latest_chunk_textbox = gr.Textbox(label="Latest Transcript Chunk", lines=10, interactive=False)
                status_textbox = gr.Textbox(label="Status", lines=1, interactive=False)
            with gr.Column(scale=1):
                gr.Markdown("<h3 style='color:#ffd700;'>Full Transcript & Indexing</h3>")
                full_transcript_textbox = gr.Textbox(label="Full Lecture Transcript", lines=20, interactive=False)
                with gr.Row():
                    index_button = gr.Button("Index Transcript for Search", elem_classes="accent-bg")
                    clear_button = gr.Button("Clear Full Transcript", elem_classes="accent-bg")
                indexing_status_display = gr.Textbox(label="Indexing Status", lines=2, interactive=False)
    
    # Tab 2
    with gr.Tab("💬 Query Lecture Content") as tab2:
        gr.Markdown("<h3 style='color:#ffd700;'>Ask a question about the lecture content</h3>")
        with gr.Row():
            query_input_textbox = gr.Textbox(
                label="Ask a question",
                placeholder="E.g., What lesson did Sam learn?",
                lines=2
            )
            ask_button = gr.Button("Ask Question", elem_classes="accent-bg")
        answer_display = gr.Markdown(
            "💡 Answer will appear here...",
            elem_classes="query-answer-box golden-panel"
        )
    
    # Tab 3
    with gr.Tab("📝 Quiz Generator") as tab3:
        scoreboard = gr.Markdown("Score: 0 | Streak: 0", elem_id="quiz-scoreboard")
        gr.Markdown("<h3 style='color:#ffd700;'>Generate Quiz from Transcript</h3>")
        gr.Markdown("<p class='golden-panel'>Click <strong>Generate Quiz</strong> to start. Answer each question and review your score and correct answer streak after each question.</p>")
        generate_btn = gr.Button("Generate Quiz", elem_classes="accent-bg")
        quiz_question = gr.Markdown("Question will appear here", elem_classes="golden-panel")
        with gr.Row():
            option_button1 = gr.Button("Option 1", elem_classes="accent-bg")
            option_button2 = gr.Button("Option 2", elem_classes="accent-bg")
            option_button3 = gr.Button("Option 3", elem_classes="accent-bg")
            option_button4 = gr.Button("Option 4", elem_classes="accent-bg")
        feedback_box = gr.Textbox(label="Feedback", interactive=False, elem_classes="golden-panel")
        next_btn = gr.Button("Next Question", elem_classes="accent-bg")
    
    # Tab 4 - FLASHCARDS TAB
    with gr.Tab("🗂️ Flashcards") as tab4:
        gr.Markdown("<h3 style='color:#ffd700;'>Study with Flashcards</h3>")
        gr.Markdown("<p class='golden-panel'>Generate flashcards from your transcript and study key concepts. Click through cards, test your knowledge, and track your progress.</p>")
        
        # Progress and controls row
        with gr.Row():
            flashcard_progress = gr.Markdown("0/0", elem_classes="flashcard-progress")
            generate_flashcards_btn = gr.Button("Generate Flashcards", elem_classes="accent-bg")
        
        # Main flashcard display
        flashcard_question_display = gr.Markdown("Click 'Generate Flashcards' to start studying!", elem_classes="flashcard-question")
        flashcard_answer_display = gr.Markdown("", elem_classes="flashcard-answer")
        
        # Control buttons
        with gr.Row():
            show_answer_btn = gr.Button("Show Answer", elem_classes="accent-bg")
            prev_card_btn = gr.Button("← Previous", elem_classes="accent-bg")
            next_card_btn = gr.Button("Next →", elem_classes="accent-bg")
        
        # Knowledge assessment buttons
        with gr.Row():
            mark_known_btn = gr.Button("✓ I Know This", elem_classes="accent-bg")
            mark_unknown_btn = gr.Button("✗ Need to Review", elem_classes="accent-bg")
        
        # Feedback area
        flashcard_feedback = gr.Textbox(label="Status", interactive=False, elem_classes="golden-panel")
    
    # Tab 5 - SIMPLIFIED MIND MAP TAB
    with gr.Tab("🧠 Mind Maps") as tab5:
        gr.Markdown("<h3 style='color:#ffd700;'>Simple Visual Knowledge Map</h3>")
        gr.Markdown("<p class='golden-panel'>Generate a clean, simple mind map with central topic and organized branches - perfect for quick understanding!</p>")
        
        # Control button
        generate_mindmap_btn = gr.Button("Generate Mind Map", elem_classes="accent-bg")
        
        # Mind map display area
        mindmap_display = gr.HTML(
            value="<div class='mindmap-display'><p style='text-align: center; color: #caa44d; font-family: Playfair Display, serif; font-size: 16px; padding: 50px;'>Click 'Generate Mind Map' to create a simple, clean visual map!</p></div>",
            elem_classes="mindmap-display"
        )
        
        # Status feedback
        mindmap_feedback = gr.Textbox(label="Status", interactive=False, elem_classes="golden-panel", value="Ready to generate a simple mind map.")
    
    # Button Callbacks for existing features
    transcribe_button.click(
        fn=handle_transcription_request,
        inputs=[audio_input],
        outputs=[latest_chunk_textbox, full_transcript_textbox, audio_input, status_textbox, transcription_input_status_textbox]
    )
    
    index_button.click(
        fn=handle_indexing_request,
        inputs=[full_transcript_textbox],
        outputs=[indexing_status_display]
    )
    
    clear_button.click(
        fn=clear_transcript_data,
        inputs=None,
        outputs=[full_transcript_textbox, status_textbox]
    )
    
    ask_button.click(
        fn=handle_query_request,
        inputs=[query_input_textbox],
        outputs=[answer_display]
    )
    
    generate_btn.click(
        fn=generate_quiz_and_buttons,
        inputs=[full_transcript_textbox],
        outputs=[quiz_question, option_button1, option_button2, option_button3, option_button4, feedback_box, scoreboard]
    )
    
    option_button1.click(
        fn=lambda: select_answer_and_update(0),
        inputs=[],
        outputs=[quiz_question, option_button1, option_button2, option_button3, option_button4, feedback_box, scoreboard]
    )
    
    option_button2.click(
        fn=lambda: select_answer_and_update(1),
        inputs=[],
        outputs=[quiz_question, option_button1, option_button2, option_button3, option_button4, feedback_box, scoreboard]
    )
    
    option_button3.click(
        fn=lambda: select_answer_and_update(2),
        inputs=[],
        outputs=[quiz_question, option_button1, option_button2, option_button3, option_button4, feedback_box, scoreboard]
    )
    
    option_button4.click(
        fn=lambda: select_answer_and_update(3),
        inputs=[],
        outputs=[quiz_question, option_button1, option_button2, option_button3, option_button4, feedback_box, scoreboard]
    )
    
    next_btn.click(
        fn=advance_to_next_question,
        inputs=[],
        outputs=[quiz_question, option_button1, option_button2, option_button3, option_button4, feedback_box, scoreboard]
    )
    
    # FLASHCARD CALLBACKS
    generate_flashcards_btn.click(
        fn=generate_flashcards,
        inputs=[full_transcript_textbox],
        outputs=[flashcard_question_display, flashcard_answer_display, flashcard_feedback, flashcard_progress, show_answer_btn]
    )
    
    show_answer_btn.click(
        fn=toggle_flashcard_answer,
        inputs=[],
        outputs=[flashcard_question_display, flashcard_answer_display, flashcard_feedback, flashcard_progress, show_answer_btn]
    )
    
    mark_known_btn.click(
        fn=mark_card_known,
        inputs=[],
        outputs=[flashcard_question_display, flashcard_answer_display, flashcard_feedback, flashcard_progress, show_answer_btn]
    )
    
    mark_unknown_btn.click(
        fn=mark_card_unknown,
        inputs=[],
        outputs=[flashcard_question_display, flashcard_answer_display, flashcard_feedback, flashcard_progress, show_answer_btn]
    )
    
    next_card_btn.click(
        fn=advance_flashcard,
        inputs=[],
        outputs=[flashcard_question_display, flashcard_answer_display, flashcard_feedback, flashcard_progress, show_answer_btn]
    )
    
    prev_card_btn.click(
        fn=previous_flashcard,
        inputs=[],
        outputs=[flashcard_question_display, flashcard_answer_display, flashcard_feedback, flashcard_progress, show_answer_btn]
    )
    
    # MIND MAP CALLBACK
    generate_mindmap_btn.click(
        fn=generate_mindmap,
        inputs=[full_transcript_textbox],
        outputs=[mindmap_display, mindmap_feedback]
    )

app.launch()
