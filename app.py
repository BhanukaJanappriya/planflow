import os
import json
from flask import Flask, render_template, request, jsonify, Response
from dotenv import load_dotenv
from crew import PlanFlowCrew
from groq import Groq
from agents import PlanFlowAgents
from tasks import PlanFlowTasks
# Corrected import statement for BaseTool
from crewai_tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field

# Load environment variables from .env file
load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# --- Custom CrewAI Tool ---
# Define the input schema for the tool
class HardcodedSearchToolSchema(BaseModel):
    query: str = Field(description="The query string used to search the hardcoded data.")

# A tool that simulates a search on a hardcoded data file
class HardcodedSearchTool(BaseTool):
    name: str = "Hardcoded Search Tool"
    description: str = "A tool that simulates a search by finding relevant data from a pre-defined JSON file."
    args_schema: Type[HardcodedSearchToolSchema] = HardcodedSearchToolSchema
    data: list

    def _run(self, query: str):
        """Simulates a search by returning relevant data from the hardcoded file."""
        query_lower = query.lower()
        results = []
        for item in self.data:
            if query_lower in json.dumps(item).lower():
                results.append(item)
        
        return json.dumps(results, indent=2)

# Load sample data for the HardcodedSearchTool
with open('data/sample_data.json', 'r') as f:
    sample_data = json.load(f)
    hardcoded_tool_instance = HardcodedSearchTool(data=sample_data)

# --- Routes ---

@app.route('/')
def index():
    """Renders the main page of the application."""
    return render_template('index.html')

@app.route('/generate_plan', methods=['POST'])
def generate_plan():
    """
    Endpoint to trigger the multi-agent event planning process.
    It takes a user request and streams the real-time agent output.
    """
    user_request = request.json.get('user_request')
    if not user_request:
        return jsonify({'error': 'No request provided'}), 400

    def generate():
        """Generator function to stream agent output."""
        try:
            # Initialize LLM and agent factory
            llm = Groq(api_key=os.getenv('GROQ_API_KEY'), model='llama3-8b-8192')
            agent_factory = PlanFlowAgents(llm)

            # Instantiate agents using the factory
            planner_agent = agent_factory.planner_agent()
            researcher_agent = agent_factory.researcher_agent(tool=hardcoded_tool_instance)
            summarizer_agent = agent_factory.summarizer_agent()
            finalizer_agent = agent_factory.finalizer_agent()

            # Instantiate task factory
            task_factory = PlanFlowTasks(planner_agent, researcher_agent, summarizer_agent, finalizer_agent)
            
            # Instantiate the crew
            crew = PlanFlowCrew(user_request, planner_agent, researcher_agent, summarizer_agent, finalizer_agent, task_factory)

            # Define a callback to stream output
            def callback(output):
                yield f"data: {json.dumps({'output': output})}\n\n"
            
            # Kick off the crew with the streaming callback
            crew.kickoff_stream(callback=callback)

        except Exception as e:
            # Send error message to the frontend
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return Response(generate(), mimetype='text/event-stream')

if __name__ == '__main__':
    app.run(debug=True)