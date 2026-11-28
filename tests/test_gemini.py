from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import GOOGLE_API_KEY, GEMINI_MODEL

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0.2
)

# Send a prompt to Gemini
response = llm.invoke(
    "Explain what Java is in two sentences."
)

# Display the response
print(response.text)
