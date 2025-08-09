import os
from crewai import Crew, Process
from groq import Groq
from agents import PlanFlowAgents
from tasks import PlanFlowTasks

class PlanFlowCrew:
    """
    Orchestrates the PlanFlow crew to generate an event plan.
    """
    def __init__(self, user_request, planner_agent, researcher_agent, summarizer_agent, finalizer_agent, task_factory):
        self.user_request = user_request
        self.planner_agent = planner_agent
        self.researcher_agent = researcher_agent
        self.summarizer_agent = summarizer_agent
        self.finalizer_agent = finalizer_agent
        self.task_factory = task_factory

    def kickoff_stream(self, callback):
        """
        Creates and runs the CrewAI process, streaming the output.
        """
        crew = Crew(
            agents=[self.planner_agent, self.researcher_agent, self.summarizer_agent, self.finalizer_agent],
            tasks=[
                self.task_factory.plan_request_task(self.user_request),
                self.task_factory.research_task(),
                self.task_factory.summarize_task(),
                self.task_factory.finalize_task()
            ],
            process=Process.sequential,
            verbose=2,
            full_output=True
        )

        result = crew.kickoff(inputs={'user_request': self.user_request}, callbacks=[callback])
        
        # The result from `kickoff` should be handled
        # The streaming happens via the callback.
        return result