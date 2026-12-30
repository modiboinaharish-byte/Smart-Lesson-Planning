import streamlit as st
import sqlite3
import os
from io import BytesIO
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_community.vectorstores import FAISS


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Smart Lesson Planning RAG",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Smart Lesson Planning RAG Application")
st.write("AI-powered syllabus analysis and lesson recovery planning")


# ==================================================
# DATABASE CONFIGURATION
# ==================================================

DB_NAME = "lesson_progress.db"
FAISS_FOLDER = "faiss_index"


def init_database():

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS lessons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT UNIQUE,
            status TEXT DEFAULT 'Pending'
        )
    """)

    conn.commit()
    conn.close()


def add_lesson(topic):

    topic = topic.strip()

    if not topic:
        return

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "INSERT OR IGNORE INTO lessons (topic) VALUES (?)",
        (topic,)
    )

    conn.commit()
    conn.close()


def get_lessons():

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM lessons ORDER BY id"
    )

    data = cursor.fetchall()

    conn.close()

    return data


def update_lesson(lesson_id, status):

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "UPDATE lessons SET status=? WHERE id=?",
        (status, lesson_id)
    )

    conn.commit()
    conn.close()


def delete_lesson(lesson_id):

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM lessons WHERE id=?",
        (lesson_id,)
    )

    conn.commit()
    conn.close()


init_database()


# ==================================================
# API CONFIGURATION
# ==================================================

api_key = st.secrets.get("GOOGLE_API_KEY", "")

if not api_key:
    st.error(
        "Google API key not found. "
        "Please add it to .streamlit/secrets.toml."
    )
    st.stop()


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key
)


# ==================================================
# SESSION STATE AND PERMANENT FAISS LOADING
# ==================================================

if "vectorstore" not in st.session_state:

    st.session_state.vectorstore = None

    if os.path.exists(
        os.path.join(FAISS_FOLDER, "index.faiss")
    ):

        try:

            st.session_state.vectorstore = FAISS.load_local(
                FAISS_FOLDER,
                embeddings,
                allow_dangerous_deserialization=True
            )

        except Exception as e:

            st.warning(
                f"Could not load saved syllabus: {e}"
            )


if "document_count" not in st.session_state:
    st.session_state.document_count = 0

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "extracted_topics" not in st.session_state:
    st.session_state.extracted_topics = ""


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def get_response_text(response):

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):

                if item.get("type") == "text":
                    parts.append(item.get("text", ""))

        return "\n".join(parts)

    return str(content)


def get_syllabus_context(question, k=5):

    if st.session_state.vectorstore is None:
        return "", []

    results = st.session_state.vectorstore.similarity_search(
        question,
        k=k
    )

    context = ""
    sources = []

    for doc in results:

        filename = doc.metadata.get(
            "source", "Unknown"
        )

        page = doc.metadata.get(
            "page", "Unknown"
        )

        context += (
            f"\nSource: {filename}, Page: {page}\n"
            f"{doc.page_content}\n"
        )

        sources.append({
            "filename": filename,
            "page": page
        })

    return context, sources


def show_sources(sources):

    if sources:

        st.subheader("📄 Reference Sources")

        unique_sources = []

        for source in sources:

            item = (
                f"{source['filename']} - "
                f"Page {source['page']}"
            )

            if item not in unique_sources:
                unique_sources.append(item)

        for item in unique_sources:
            st.write("•", item)


def search_documents(question, k=5):

    context, sources = get_syllabus_context(
        question, k
    )

    if not context:
        return None, []

    prompt = f"""
    Answer the question using ONLY the supplied syllabus context.

    Do not invent information.

    If the answer is not available, say:
    Not specified in the uploaded syllabus.

    SYLLABUS CONTEXT:
    {context}

    QUESTION:
    {question}

    Give a clear and simple answer.
    """

    response = llm.invoke(prompt)

    return get_response_text(response), sources


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("📚 Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Upload Syllabus",
        "Topic Extraction",
        "Ask AI",
        "Exercise Checker",
        "Recovery Planner",
        "Progress Tracking"
    ]
)


# ==================================================
# 1. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("📊 Dashboard")

    lessons = get_lessons()

    total = len(lessons)

    completed = sum(
        1 for lesson in lessons
        if lesson[2] == "Completed"
    )

    pending = total - completed

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Topics", total)
    col2.metric("Completed", completed)
    col3.metric("Pending", pending)

    if total > 0:

        percentage = (
            completed / total
        ) * 100

        st.subheader("Course Completion")

        st.progress(int(percentage))

        st.write(
            f"Completed: {percentage:.1f}%"
        )

    else:

        st.info(
            "Add syllabus topics in Progress Tracking."
        )

    st.divider()

    st.subheader("Knowledge Base Status")

    if st.session_state.vectorstore is not None:

        st.success(
            "Syllabus knowledge base is loaded."
        )

    else:

        st.warning(
            "Please upload a syllabus PDF first."
        )

    st.write(
        "Uploaded PDF files:",
        st.session_state.document_count
    )

    st.write(
        "Text chunks:",
        st.session_state.chunk_count
    )


# ==================================================
# UPLOAD SYLLABUS MODULE
# ==================================================

elif page == "Upload Syllabus":

    st.header("📚 Upload Syllabus")

    st.write(
        "Upload your syllabus PDF files to build the "
        "AI-powered lesson planning knowledge base."
    )

    # Initialize session variables
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None

    if "document_count" not in st.session_state:
        st.session_state.document_count = 0

    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0

    st.divider()

    # ----------------------------------------------
    # DISPLAY CURRENT KNOWLEDGE BASE
    # ----------------------------------------------

    st.subheader("Current Knowledge Base")

    if st.session_state.vectorstore is not None:

        st.success("A syllabus knowledge base is currently loaded.")

        col1, col2 = st.columns(2)

        col1.metric(
            "PDF Pages",
            st.session_state.document_count
        )

        col2.metric(
            "Text Chunks",
            st.session_state.chunk_count
        )

    else:

        st.info("No syllabus uploaded yet.")

    st.divider()

    # ----------------------------------------------
    # REMOVE PREVIOUS SYLLABUS
    # ----------------------------------------------

    st.subheader("Remove Previous Syllabus")

    if st.button(
        "🗑️ Clear Previous Knowledge Base",
        type="secondary"
    ):

        st.session_state.vectorstore = None
        st.session_state.document_count = 0
        st.session_state.chunk_count = 0

        st.success("Previous knowledge base removed!")

        st.rerun()

    st.divider()

    # ----------------------------------------------
    # UPLOAD NEW PDF
    # ----------------------------------------------

    st.subheader("Upload New Syllabus PDF")

    uploaded_files = st.file_uploader(
        "Choose syllabus PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    # ----------------------------------------------
    # BUILD KNOWLEDGE BASE
    # ----------------------------------------------

    if st.button("🚀 Build Knowledge Base"):

        if not uploaded_files:

            st.warning("Please upload at least one PDF file.")

        else:

            all_documents = []
            total_pages = 0

            try:

                with st.spinner("Reading uploaded PDF files..."):

                    for uploaded_file in uploaded_files:

                        pdf = PdfReader(
                            BytesIO(uploaded_file.getvalue())
                        )

                        for page_number, page in enumerate(
                            pdf.pages,
                            start=1
                        ):

                            page_text = page.extract_text() or ""

                            if page_text.strip():

                                all_documents.append(
                                    Document(
                                        page_content=page_text,
                                        metadata={
                                            "source": uploaded_file.name,
                                            "page": page_number
                                        }
                                    )
                                )

                            total_pages += 1

                if not all_documents:

                    st.error(
                        "No readable text found. "
                        "Please upload a text-based PDF."
                    )

                else:

                    with st.spinner(
                        "Splitting syllabus into text chunks..."
                    ):

                        text_splitter = RecursiveCharacterTextSplitter(
                            chunk_size=1000,
                            chunk_overlap=150
                        )

                        chunks = text_splitter.split_documents(
                            all_documents
                        )

                    with st.spinner(
                        "Creating Gemini embeddings and FAISS index..."
                    ):

                        new_vectorstore = FAISS.from_documents(
                            chunks,
                            embeddings
                        )

                        # Replace the old knowledge base
                        st.session_state.vectorstore = new_vectorstore

                        st.session_state.document_count = total_pages

                        st.session_state.chunk_count = len(chunks)

                    st.success(
                        "New syllabus knowledge base created successfully!"
                    )

                    st.metric("Total PDF Pages", total_pages)

                    st.metric("Total Text Chunks", len(chunks))

                    st.info(
                        "Your previous in-memory knowledge base "
                        "has been replaced with the new syllabus."
                    )

            except Exception as e:

                st.error(
                    f"Unable to process PDF: {str(e)}"
                )

    st.divider()

    st.caption(
        "Smart Lesson Planning RAG Application | "
        "Syllabus Management"
    )


# ==================================================
# 3. TOPIC EXTRACTION
# ==================================================

elif page == "Topic Extraction":

    st.header("📑 Automatic Syllabus Topic Extraction")

    st.write(
        "Extract unit names and topics from your syllabus."
    )

    if st.session_state.vectorstore is None:

        st.warning(
            "Upload a syllabus PDF first."
        )

    else:

        if st.button("Extract Syllabus Topics"):

            with st.spinner(
                "Extracting topics using Gemini..."
            ):

                try:

                    results = st.session_state.vectorstore.similarity_search(
                        "syllabus units chapters topics course contents",
                        k=20
                    )

                    context = "\n\n".join(
                        doc.page_content
                        for doc in results
                    )

                    prompt = f"""
                    Extract syllabus topics from the context.

                    Instructions:
                    1. Organize topics unit-wise.
                    2. Include unit names and topic names.
                    3. Do not invent topics.
                    4. Keep original wording.
                    5. Return one topic per line.

                    Format:

                    Unit 1: Unit Name
                    - Topic 1
                    - Topic 2

                    SYLLABUS:
                    {context}
                    """

                    response = llm.invoke(prompt)

                    st.session_state.extracted_topics = (
                        get_response_text(response)
                    )

                except Exception as e:

                    st.error(
                        f"Extraction error: {e}"
                    )

        if st.session_state.extracted_topics:

            st.subheader("Extracted Topics")

            edited_topics = st.text_area(
                "Review and edit the topics:",
                value=st.session_state.extracted_topics,
                height=300
            )

            if st.button(
                "Save Topics to Progress Tracking"
            ):

                saved_count = 0

                for line in edited_topics.splitlines():

                    topic = line.strip()

                    if topic.startswith("-"):

                        topic = topic[1:].strip()

                    elif topic.lower().startswith("unit "):

                        continue

                    else:

                        continue

                    if topic:

                        before = len(get_lessons())

                        add_lesson(topic)

                        after = len(get_lessons())

                        if after > before:
                            saved_count += 1

                st.success(
                    f"{saved_count} new topics saved successfully!"
                )


# ==================================================
# 4. ASK AI
# ==================================================

elif page == "Ask AI":

    st.header("🤖 Ask AI About Your Syllabus")

    question = st.text_area(
        "Enter your question:",
        placeholder="Example: Explain Unit 1 topics."
    )

    if st.button("Get AI Answer"):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

        elif st.session_state.vectorstore is None:

            st.warning(
                "Upload a syllabus PDF first."
            )

        else:

            with st.spinner(
                "Searching syllabus and generating answer..."
            ):

                try:

                    answer, sources = search_documents(
                        question,
                        k=5
                    )

                    st.subheader("AI Answer")

                    st.write(answer)

                    show_sources(sources)

                except Exception as e:

                    st.error(
                        f"Error: {e}"
                    )


# ==================================================
# 5. EXERCISE CHECKER
# ==================================================

elif page == "Exercise Checker":

    st.header("📝 Compulsory Exercise Checker")

    st.write(
        "Check whether an exercise is compulsory or optional."
    )

    exercise_question = st.text_area(
        "Enter exercise details:",
        placeholder="Example: Is Exercise 1 compulsory?"
    )

    if st.button("Check Exercise"):

        if not exercise_question.strip():

            st.warning(
                "Enter an exercise question."
            )

        elif st.session_state.vectorstore is None:

            st.warning(
                "Upload a syllabus PDF first."
            )

        else:

            with st.spinner(
                "Checking syllabus..."
            ):

                try:

                    context, sources = get_syllabus_context(
                        exercise_question,
                        k=12
                    )

                    prompt = f"""
                    Check the exercise using ONLY the syllabus context.

                    Classify it as:
                    - Compulsory
                    - Optional
                    - Not specified

                    Rules:
                    - Compulsory only if explicitly required.
                    - Optional only if explicitly stated optional.
                    - If unclear, mark Not specified.
                    - Do not guess.

                    SYLLABUS:
                    {context}

                    QUESTION:
                    {exercise_question}

                    Give:
                    1. Classification
                    2. Reason
                    3. Supporting syllabus evidence
                    """

                    response = llm.invoke(prompt)

                    st.subheader(
                        "Exercise Status"
                    )

                    st.write(
                        get_response_text(response)
                    )

                    show_sources(sources)

                except Exception as e:

                    st.error(
                        f"Error: {e}"
                    )


# ==================================================
# 6. RECOVERY PLANNER
# ==================================================

elif page == "Recovery Planner":

    st.header("📅 Lesson Recovery Planner")

    st.write(
        "Create a timetable to recover cancelled classes."
    )

    cancelled_classes = st.number_input(
        "Number of cancelled classes",
        min_value=1,
        value=3
    )

    available_classes = st.number_input(
        "Available classes per week",
        min_value=1,
        value=5
    )

    weeks = st.number_input(
        "Number of recovery weeks",
        min_value=1,
        value=2
    )

    class_minutes = st.number_input(
        "Minutes per class",
        min_value=15,
        value=50
    )

    teacher_notes = st.text_area(
        "Additional teacher instructions"
    )

    if st.button("Generate Recovery Timetable"):

        if st.session_state.vectorstore is None:

            st.warning("Upload syllabus first.")

        else:

            with st.spinner("Creating recovery timetable..."):

                try:

                    context, sources = get_syllabus_context(
                        "Complete syllabus units topics and compulsory exercises",
                        k=8
                    )

                    prompt = f"""
You are a smart lesson planning assistant.

Create a realistic lesson recovery timetable.

Use ONLY the syllabus topics provided below.
Do not invent topics.
Preserve explicitly compulsory exercises.
If compulsory status is unclear, say Not specified.

CANCELLED CLASSES: {cancelled_classes}

AVAILABLE CLASSES PER WEEK: {available_classes}

RECOVERY WEEKS: {weeks}

MINUTES PER CLASS: {class_minutes}

TEACHER INSTRUCTIONS:
{teacher_notes}

SYLLABUS CONTEXT:
{context}

Create a week-wise timetable containing:
1. Week
2. Topics
3. Activities
4. Exercises
5. Time allocation

Explain how missed classes will be recovered.
"""

                    response = llm.invoke(prompt)

                    st.subheader(
                        "Generated Recovery Timetable"
                    )

                    st.write(
                        get_response_text(response)
                    )

                    show_sources(sources)

                except Exception as e:

                    st.error(f"Error: {e}")

# ==================================================
# 7. PROGRESS TRACKING
# ==================================================

elif page == "Progress Tracking":

    st.header("📈 Lesson Progress Tracking")

    st.subheader("Add New Topic")

    new_topic = st.text_input("Enter topic name")

    if st.button("Add Topic"):

        if new_topic.strip():
            add_lesson(new_topic)
            st.success("Topic added successfully!")
            st.rerun()
        else:
            st.warning("Please enter a topic.")

    st.divider()

    lessons = get_lessons()

    if lessons:

        total = len(lessons)

        completed = sum(
            1 for lesson in lessons
            if lesson[2] == "Completed"
        )

        pending = total - completed

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Topics", total)
        col2.metric("Completed", completed)
        col3.metric("Pending", pending)

        percentage = completed / total * 100

        st.progress(int(percentage))

        st.write(f"Course Completion: {percentage:.1f}%")

        st.subheader("Topic Details")

        for lesson in lessons:

            lesson_id, topic, status = lesson

            col1, col2, col3 = st.columns([3, 2, 1])

            col1.write(topic)

            new_status = col2.selectbox(
                "Status",
                ["Pending", "Completed"],
                index=1 if status == "Completed" else 0,
                key=f"progress_{lesson_id}"
            )

            if new_status != status:
                update_lesson(lesson_id, new_status)
                st.rerun()

            if col3.button("Delete", key=f"remove_{lesson_id}"):
                delete_lesson(lesson_id)
                st.rerun()

    else:
        st.info("No topics found. Add your first topic above.")
        
# ==========================================
# RESET OLD SYLLABUS AND PROGRESS DATA
# ==========================================

import shutil


st.divider()

st.subheader("Reset Project Data")

if st.button("🗑️ Reset All Previous Data"):

    # Clear Streamlit knowledge base
    st.session_state.vectorstore = None
    st.session_state.document_count = 0
    st.session_state.chunk_count = 0

    # Delete saved FAISS index
    if os.path.exists("faiss_index"):
        shutil.rmtree("faiss_index")

    # Clear progress tracking database
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("DELETE FROM lessons")

    conn.commit()
    conn.close()

    st.success(
        "Previous syllabus and progress data cleared successfully!"
    )

    st.rerun()