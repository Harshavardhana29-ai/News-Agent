import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import vertexai

load_dotenv("news_agent/.env")

PROJECT = os.environ["GOOGLE_CLOUD_PROJECT"]
LOCATION = os.environ["GOOGLE_CLOUD_LOCATION"]
RESOURCE_NAME = "projects/914025621211/locations/us-central1/reasoningEngines/478910981175508992"

vertexai.init(project=PROJECT, location=LOCATION)
client = vertexai.Client(project=PROJECT, location=LOCATION)
remote = client.agent_engines.get(name=RESOURCE_NAME)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(q: Query):
    events = list(remote.stream_query(user_id="public-user", message=q.question))
    answer = ""
    for event in events:
        try:
            parts = event['content']['parts']
            for part in parts:
                if 'text' in part:
                    answer = part['text']
        except:
            pass
    return {"answer": answer}