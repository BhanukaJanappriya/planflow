from crewai import Task
from textwrap import dedent

class PlanFlowTasks:
    """
    Defines the tasks for each agent in the PlanFlow crew.
    """
    def __init__(self, planner_agent, researcher_agent, summarizer_agent, finalizer_agent):
        self.planner_agent = planner_agent
        self.researcher_agent = researcher_agent
        self.summarizer_agent = summarizer_agent
        self.finalizer_agent = finalizer_agent

    def plan_request_task(self, request):
        """
        Task for the Planner Agent to break down the user request.
        """
        return Task(
            description=dedent(f"""
            Break down the following high-level event request into a series of specific, manageable sub-tasks.
            The output should be a simple, comma-separated list of tasks.
            
            User's request:
            {request}
            
            Example output: Find accommodation in Ella, Suggest travel options from Colombo, Recommend local restaurants for dinner, Create a detailed day-by-day itinerary.
            """),
            agent=self.planner_agent
        )

    def research_task(self, context, request):
        """
        Task for the Researcher Agent to find data based on the plan.
        """
        return Task(
            description=dedent(f"""
            Given the sub-tasks, search the hardcoded data source for relevant information.
            Extract details for hotels, restaurants, and transport.
            Return the raw JSON data that matches the search queries.

            User's request:
            {request}
            
            Sub-tasks from Planner Agent:
            {context}
            """),
            agent=self.researcher_agent
        )
    
    def summarize_task(self, context):
        """
        Task for the Summarizer Agent to clean and organize the research data.
        """
        return Task(
            description=dedent("""
            Synthesize the provided raw research data into a clear, easy-to-read summary.
            The summary should highlight key information like names, locations, costs, and brief descriptions for each item (hotels, restaurants, etc.).
            Do not create new information. Only summarize what is present in the data.
            """),
            agent=self.summarizer_agent
        )

    def finalize_task(self, context):
        """
        Task for the Finalizer Agent to create the final event plan.
        """
        return Task(
            description=dedent("""
            Using the summarized information, generate a professional, day-by-day event plan.
            The plan should be a detailed itinerary, including estimated costs and all the relevant details.
            Format the output in a clear, structured way, using markdown for readability.
            """),
            agent=self.finalizer_agent
        )