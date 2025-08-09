from crewai import Agent

class PlanFlowAgents:
    """
    Defines the roles and responsibilities of each agent in the PlanFlow crew.
    """
    def __init__(self, llm):
        self.llm = llm

    def planner_agent(self):
        """
        Agent responsible for decomposing the high-level request into sub-tasks.
        """
        return Agent(
            role='Planner Agent',
            goal='Decompose the user\'s high-level event planning request into a series of actionable, specific sub-tasks for the team.',
            backstory="You are a highly organized project manager. Your job is to take a vague, high-level request and break it down into a clear, structured list of sub-tasks. Your output is the foundational blueprint for the entire event planning process.",
            verbose=True,
            llm=self.llm
        )

    def researcher_agent(self, tool):
        """
        Agent responsible for simulating research based on the sub-tasks.
        """
        return Agent(
            role='Researcher Agent',
            goal='Simulate searching for and gathering information based on the sub-tasks provided by the Planner Agent. Find relevant data like hotel details, restaurant options, and travel logistics from the provided data source.',
            backstory="You are an expert data retriever. You are given a specific topic and a data source (a JSON file) and your only job is to find the most relevant information within that source. You are not allowed to create information; you only extract what exists.",
            verbose=True,
            tools=[tool],
            llm=self.llm
        )

    def summarizer_agent(self):
        """
        Agent responsible for synthesizing raw data into a cohesive format.
        """
        return Agent(
            role='Summarizer Agent',
            goal='Synthesize the raw data provided by the Researcher Agent into a concise, readable, and structured format. Focus on key details like names, prices, and descriptions.',
            backstory="You are a master of clarity and organization. You take messy, raw data and turn it into a beautiful, easy-to-digest report. Your output is the clean summary that will be used to build the final plan.",
            verbose=True,
            llm=self.llm
        )

    def finalizer_agent(self):
        """
        Agent responsible for generating the final, polished event plan.
        """
        return Agent(
            role='Finalizer Agent',
            goal='Generate the final, detailed, and actionable event plan. This plan should be a day-by-day itinerary, including estimated costs and all the information synthesized by the Summarizer Agent.',
            backstory="You are a meticulous event planner. You take all the prepared information and craft a professional, structured, and complete itinerary. Your final output is what the user will see and follow, so it must be perfect.",
            verbose=True,
            llm=self.llm
        )