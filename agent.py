# we are creating a tool
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
import datetime
from dotenv import load_dotenv
import os
load_dotenv()

# 1.tool- 1(evalute ant experrsion)
@tool
def calculator(expression:str):
    """evaluate mathmatical expression"""
    try:
        return str(eval(expression))
    except:
        return "Error: Invalid expression"

# 2tool -2 (will work on time and date)
@tool
def current_time():   #"get current date andtime"
    """Get current date and time."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


#1 tools
tools=[calculator,current_time]

#2 memory
memory=MemorySaver()

#3 brain llm 

llm=ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7
)


#now we have our 3 thibgs ready so we can build our ai agent.
agent=create_react_agent(
    model=llm,
    tools=tools,
    checkpointer=memory

)


def ask(question):
    response=agent.invoke(
        {"messages":[{"role":"user","content":question}]},
        config={"configurable":{"thread_id":"1"}}
    )
    return response["messages"][-1].content

while True:
    user_input=input('enter your question (adnd type "break" for existing....):')
    if user_input.lower()=="exit":
        break
    print("AI:",ask(user_input))

