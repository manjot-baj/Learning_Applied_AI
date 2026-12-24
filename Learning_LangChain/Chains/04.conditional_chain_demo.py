from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.schema.runnable import (
    RunnableBranch,
    RunnableLambda,
)
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model = ChatOpenAI(model="gpt-5.6-luna", temperature=0.1)


class Feedback(BaseModel):

    sentiment: Literal["positive", "negative"] = Field(
        description="Give the sentiment of the feedback"
    )


parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template="Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}",
    input_variables=["feedback"],
    partial_variables={"format_instruction": parser2.get_format_instructions()},
)

classifier_chain = prompt1 | model | parser2

# Condition
parser = StrOutputParser()

prompt2 = PromptTemplate(
    template="Write an appropriate response to this positive feedback \n {feedback}",
    input_variables=["feedback"],
)

positive_feedback_chain = prompt2 | model | parser


prompt3 = PromptTemplate(
    template="Write an appropriate response to this negative feedback \n {feedback}",
    input_variables=["feedback"],
)

negative_feedback_chain = prompt3 | model | parser


conditional_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", positive_feedback_chain),
    (lambda x: x.sentiment == "negative", negative_feedback_chain),
    RunnableLambda(lambda x: "could not find sentiment"),
)

# main chain
main_chain = classifier_chain | conditional_chain

print(main_chain.invoke({"feedback": "This is a terrible worst phone"}))

main_chain.get_graph().print_ascii()


# Output
"""
# Positive

Thank you for your positive feedback! We’re delighted to hear that you had a great experience. We truly appreciate your support and look forward to serving you again.


# Negative
We’re sorry to hear that you had a negative experience. Your feedback is important to us, and we’d appreciate the opportunity to understand what went wrong and make things right. Please share more details so we can address your concerns.

    +-------------+      
    | PromptInput |      
    +-------------+      
            *            
            *            
            *            
   +----------------+    
   | PromptTemplate |    
   +----------------+    
            *            
            *            
            *            
     +------------+      
     | ChatOpenAI |      
     +------------+      
            *            
            *            
            *            
+----------------------+ 
| PydanticOutputParser | 
+----------------------+ 
            *            
            *            
            *            
       +--------+        
       | Branch |        
       +--------+        
            *            
            *            
            *            
    +--------------+     
    | BranchOutput |     
    +--------------+     
"""
