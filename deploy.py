import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path='news_agent/.env')

import vertexai
from vertexai.preview.reasoning_engines import AdkApp
from vertexai import agent_engines
from news_agent.agent import root_agent

PROJECT  = os.environ['GOOGLE_CLOUD_PROJECT']
LOCATION = os.environ['GOOGLE_CLOUD_LOCATION']
BUCKET   = f'gs://{PROJECT}-agent-staging'

vertexai.init(project=PROJECT, location=LOCATION, staging_bucket=BUCKET)

app = AdkApp(agent=root_agent)

client = vertexai.Client(project=PROJECT, location=LOCATION)

remote = client.agent_engines.create(
    agent=app,
    config={
        'requirements': [
            'google-cloud-aiplatform[agent_engines,adk]',
            'python-dotenv',
            'pydantic',
            'cloudpickle',
        ],
        'display_name': 'News Agent',
        'staging_bucket': BUCKET,
    }
)

print("SUCCESS. Your resource name is:")
for attr in ['name', 'resource_name', 'gca_resource']:
    try:
        print(f"{attr}:", getattr(remote, attr))
    except:
        pass

print("\nFull object:")
print(remote)