import os
from crewai import Crew, Process
from groq import Groq
from agents import PlanFlowAgents
from tasks import PlanFlowTasks

class PlanFlowCrew:
    """
    Orchestrates the PlanFlow crew to generate an event plan.
    """
    def __init__(self, user_request, planner_agent, researcher_agent, summarizer_agent, finalizer_agent, planning_tasks, research_tasks, summarization_tasks, finalizing_tasks):
        self.user_request = user_request
        self.planner_agent = planner_agent
        self.researcher_agent = researcher_agent
        self.summarizer_agent = summarizer_agent
        self.finalizer_agent = finalizer_agent
        self.planning_tasks = planning_tasks
        self.research_tasks = research_tasks
        self.summarization_tasks = summarization_tasks
        self.finalizing_tasks = finalizing_tasks

    def kickoff_stream(self, callback):
        """
        Creates and runs the CrewAI process, streaming the output.
        """
        crew = Crew(
            agents=[self.planner_agent, self.researcher_agent, self.summarizer_agent, self.finalizer_agent],
            tasks=[
                self.planning_tasks.plan_request_task(self.user_request),
                self.research_tasks.research_task(),
                self.summarization_tasks.summarize_task(),
                self.finalizing_tasks.finalize_task()
            ],
            process=Process.sequential,
            verbose=2,
            max_rpm=29 # Groq's RPM limit
        )

        result = crew.kickoff(inputs={'user_request': self.user_request}, callbacks=[callback])
        
        # The result from `kickoff` should be handled
        # The streaming happens via the callback.
        return result

if __name__ == '__main__':
    # This block is for demonstration purposes to show how the crew works
    # It won't be run by the Flask app directly.
    from dotenv import load_dotenv
    load_dotenv()
    llm = Groq(api_key=os.getenv('GROQ_API_KEY'))
    
    # Instantiate agents
    agents = PlanFlowAgents(llm)
    planner = agents.planner_agent()
    researcher = agents.researcher_agent()
    summarizer = agents.summarizer_agent()
    finalizer = agents.finalizer_agent()

    # Instantiate tasks
    tasks = PlanFlowTasks(planner, researcher, summarizer, finalizer)
    
    crew = Crew(
        agents=[planner, researcher, summarizer, finalizer],
        tasks=[
            tasks.plan_request_task("Plan a weekend trip to Ella for 4 people with a budget of LKR 50,000 per person, focusing on scenic views and local food"),
            tasks.research_task(),
            tasks.summarize_task(),
            tasks.finalize_task()
        ],
        process=Process.sequential,
        verbose=2
    )

    result = crew.kickoff()
    print("\n\n########################")
    print("## Final Plan")
    print("########################")
    print(result)