import os
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)
chave = os.getenv("GEMINI_API_KEY", "")
print("Prefixo:", chave[:3], "| tamanho:", len(chave))

client = genai.Client(api_key=chave)
r = client.models.generate_content(model="gemini-3.8-flash", contents="Responda apenas: OK")
print(r.text)