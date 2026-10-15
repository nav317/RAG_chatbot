import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Ensure environment variables for LangSmith are respected
os.environ["LANGSMITH_TRACING"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGSMITH_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
if os.getenv("LANGSMITH_API_KEY"):
    os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "research-agent-prod")

class ResearchAgent:
    def __init__(self):
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model_name = os.getenv("OLLAMA_MODEL", "llama3.2:1b")  # Updated default
        
        self.llm = ChatOllama(
            base_url=self.ollama_base_url,
            model=self.model_name,
            temperature=0.3,
            validate_model_on_init=True
        )
        # ... rest of your code
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert autonomous research analyst. Provide a comprehensive, well-structured executive daily summary on the requested topic, highlighting key trends, insights, and takeaways."),
            ("user", "Conduct research and generate a daily briefing summary on the following topic or trend: {topic}")
        ])
        
        self.chain = self.prompt | self.llm | StrOutputParser()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True
    )
    def run_research(self, topic: str) -> str:
        """Executes the research chain with built-in exponential backoff retries."""
        try:
            summary = self.chain.invoke({"topic": topic})
            return summary
        except Exception as e:
            raise RuntimeError(f"LLM Generation failed: {str(e)}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=5),
        retry=retry_if_exception_type(Exception),
        reraise=True
    )
    def send_email_summary(self, topic: str, content: str):
        """Sends the generated summary via SMTP email."""
        smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
        smtp_port = int(os.getenv("SMTP_PORT", 587))
        smtp_user = os.getenv("SMTP_USER")
        smtp_password = os.getenv("SMTP_PASSWORD")
        recipient = os.getenv("EMAIL_RECIPIENT")

        if not smtp_user or not smtp_password or not recipient:
            raise ValueError("SMTP credentials or recipient email are not fully configured.")

        msg = MIMEMultipart()
        msg["From"] = smtp_user
        msg["To"] = recipient
        msg["Subject"] = f"Daily Research Briefing: {topic}"

        html_content = f"""
        <html>
          <body>
            <h2>Automated Research Briefing</h2>
            <p><strong>Topic:</strong> {topic}</p>
            <hr>
            <div>{content.replace(chr(10), '<br>')}</div>
            <hr>
            <p><small>Generated locally via Ollama ({self.model_name}) and monitored via LangSmith.</small></p>
          </body>
        </html>
        """
        msg.attach(MIMEText(html_content, "html"))

        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_password)
            server.sendmail(smtp_user, recipient, msg.as_string())
			
			
			