import os
import json
from flask import Flask, render_template, request, jsonify, stream_with_context, Response
from dotenv import load_dotenv
from crew import PlanFlowCrew
from groq import Groq
from crewai import Agent, Task, Crew, Process
from agents import PlannerAgent, ResearcherAgent, SummarizerAgent, FinalizerAgent
from tasks import PlanningTasks, ResearchTasks, SummarizationTasks, FinalizingTasks

# Load environment variables from .env file
load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# Load sample data for the Researcher Agent
with open('data/sample_data.json', 'r') as f:
    sample_data = json.load(f)

# Hardcoded data file for the Researcher Agent
class HardcodedTool:
    def __init__(self, data):
        self.data = data
    
    def search(self, query):
        """Simulates a search by returning relevant data from the hardcoded file."""
        query_lower = query.lower()
        results = []
        for item in self.data:
            # Simple keyword matching for demonstration purposes
            if query_lower in json.dumps(item).lower():
                results.append(item)
        
        return json.dumps(results, indent=2)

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
            # Instantiate agents and tasks
            planner_agent = PlannerAgent(llm_client=Groq(api_key=os.getenv('GROQ_API_KEY')))
            researcher_agent = ResearcherAgent(llm_client=Groq(api_key=os.getenv('GROQ_API_KEY')), tool=HardcodedTool(sample_data))
            summarizer_agent = SummarizerAgent(llm_client=Groq(api_key=os.getenv('GROQ_API_KEY')))
            finalizer_agent = FinalizerAgent(llm_client=Groq(api_key=os.getenv('GROQ_API_KEY')))
            
            planning_tasks = PlanningTasks(planner_agent)
            research_tasks = ResearchTasks(researcher_agent)
            summarization_tasks = SummarizationTasks(summarizer_agent)
            finalizing_tasks = FinalizingTasks(finalizer_agent)
            
            # Instantiate the crew
            crew = PlanFlowCrew(user_request, planner_agent, researcher_agent, summarizer_agent, finalizer_agent, planning_tasks, research_tasks, summarization_tasks, finalizing_tasks)

            # Define a callback to stream output
            def callback(output):
                # Send the output to the frontend with a specific delimiter
                yield f"data: {json.dumps({'output': output})}\n\n"

            # Kick off the crew with the streaming callback
            crew.kickoff_stream(callback=callback)

        except Exception as e:
            # Send error message to the frontend
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return Response(stream_with_context(generate()), mimetype='text/event-stream')

if __name__ == '__main__':
    app.run(debug=True)