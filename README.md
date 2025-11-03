Sonar Mind is a Generative AI–driven educational platform designed to improve accessibility and engagement in classrooms.
It transcribes live or recorded lectures, organizes the content into searchable formats, and empowers students through intelligent Q&A, automatic quiz generation, flashcards, and visual mind maps — all within an interactive Gradio interface.

This project aims to bridge educational accessibility gaps for students with hearing impairments, attention challenges, or different learning needs by combining Speech-to-Text, Retrieval-Augmented Generation (RAG), and Generative AI technologies.

🧠 Key Features

🎙️ Speech-to-Text Transcription — Converts live or uploaded audio lectures into accurate transcripts using Google Gemini’s STT model.

🔍 Retrieval-Augmented Question Answering (RAG) — Lets students query lecture content in natural language and receive context-aware answers.

📝 Automatic Quiz Generation — Creates interactive multiple-choice quizzes directly from lecture transcripts for self-assessment.

🗂️ Flashcards for Active Recall — Builds concise flashcards from lecture content to reinforce memory and understanding.

🧩 Mind Map Generation — Generates simple, structured mind maps for quick visual comprehension of topics.

🎨 Retro-Themed Gradio UI — Elegant gold-on-black interface for a clean, accessible user experience.

🎯 Objectives

Bridge Educational Accessibility Gaps

Provide automated transcription and equitable content access for all students.

Transform Passive Learning into Interactive Education

Convert static lectures into interactive, queryable digital experiences.

Enhance Learning Retention and Self-Assessment

Enable personalized quizzes and flashcards for better recall and self-paced learning.

Promote Inclusive, Equitable Learning

Ensure that no student is left behind due to physical or cognitive barriers.

⚙️ System Workflow

Audio Upload → User uploads recorded lecture audio.

Transcription → Gemini STT transcribes speech into text.

Chunking & Embedding → Text is split into small sections and stored in ChromaDB for vector-based search.

RAG-Based Q&A → Users ask questions; Gemini retrieves and generates context-grounded answers.

Quiz & Flashcards → Automatic generation of study aids from transcripts.

Visualization → Mind maps summarize key lecture points for better retention.

UI Interaction → All features integrated into an intuitive Gradio interface.