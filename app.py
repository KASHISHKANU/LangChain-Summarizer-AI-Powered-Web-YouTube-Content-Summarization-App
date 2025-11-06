import validators, streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_openai import ChatOpenAI
import yt_dlp
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")

# Streamlit setup
st.set_page_config(page_title="LangChain: Summarize Text From YT or Website", page_icon="🦜")
st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader("Summarize URL")

# Sidebar for API key input
with st.sidebar:
    openai_api_key = st.text_input("OpenAI API Key", value=openai_api_key or "", type="password")

# URL input
generic_url = st.text_input("Enter YouTube or Website URL", label_visibility="collapsed")

# Initialize LLM
llm = ChatOpenAI(model="gpt-4-turbo", openai_api_key=openai_api_key, temperature=0)

# Prompt Template
prompt_template = """
Provide a clear and concise 250-300 word summary of the following content:
{text}

Summary:
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

# Summarization pipeline
summarizer = RunnableSequence(prompt | llm | StrOutputParser())


def summarize_text(text):
    """Generate summary using LangChain Runnable pipeline."""
    return summarizer.invoke({"text": text})


# Main logic
if st.button("Summarize the Content from YT or Website"):
    if not openai_api_key.strip() or not generic_url.strip():
        st.error("Please provide both the OpenAI API Key and a valid URL.")
    elif not validators.url(generic_url):
        st.error("Please enter a valid YouTube or Website URL.")
    else:
        try:
            with st.spinner("Fetching and summarizing content..."):

                # ---------- YouTube Section ----------
                if "youtube.com" in generic_url or "youtu.be" in generic_url:
                    try:
                        # First try fetching transcript
                        loader = YoutubeLoader.from_youtube_url(
                            generic_url,
                            add_video_info=True,
                            language=["en"]
                        )
                        docs = loader.load()

                    except Exception:
                        # Fallback using yt_dlp
                        st.warning("⚠️ Transcript unavailable — fetching video description instead...")
                        ydl_opts = {"quiet": True, "skip_download": True}
                        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                            info = ydl.extract_info(generic_url, download=False)
                        title = info.get("title", "")
                        desc = info.get("description", "")
                        text = f"Title: {title}\n\nDescription:\n{desc}"
                        docs = [{"page_content": text}]

                # ---------- Website Section ----------
                else:
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=False,
                        headers={
                            "User-Agent": (
                                "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) "
                                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"
                            )
                        },
                    )
                    docs = loader.load()

                # Combine document text
                full_text = "\n\n".join(
                    d.page_content if hasattr(d, "page_content") else d["page_content"] for d in docs
                )

                # Generate and display summary
                output_summary = summarize_text(full_text)
                st.success(output_summary)

        except Exception as e:
            st.exception(f"Exception: {e}")
