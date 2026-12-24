from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-5.6-luna", temperature=0.5)

# 1st Prompt -> Detail Report
template1 = PromptTemplate(
    template="Write a Detailed Report on {topic}", input_variables=["topic"]
)

# 2nd Prompt -> Summarize
template2 = PromptTemplate(
    template="Write a 5 line summary on the following text. \n {text}",
    input_variables=["text"],
)

# without output parser
# prompt1 = template1.invoke({"topic": "black_hole"})
# report_result = model.invoke(prompt1)

# prompt2 = template2.invoke({"text": report_result.content})
# summary_result = model.invoke(prompt2)
# print(summary_result.content)

# Output
"""
Black holes are regions of spacetime where gravity is so strong that even light cannot escape beyond the event horizon.  
They form mainly through massive-star collapse, direct gas collapse, or mergers, and range from stellar-mass to supermassive objects.  
Their presence is detected through accretion-disk radiation, stellar motion, gravitational lensing, gravitational waves, and black-hole shadows.  
Black holes exhibit extreme effects such as time dilation, gravitational redshift, tidal forces, and relativistic jets.  
They remain central to research on galaxy evolution, quantum gravity, Hawking radiation, and the black-hole information paradox.
"""


# with output parser
parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic": "black hole"})

print(result)

# Output
"""
Black holes are regions of spacetime with gravity so strong that nothing, not even light, can escape beyond the event horizon.  
They form mainly from collapsing massive stars and can grow through accretion and mergers.  
Black holes are detected through their effects on nearby matter, light, stars, and spacetime, including gravitational waves and shadows.  
Their intense gravity causes time dilation, gravitational redshift, tidal forces, accretion disks, and powerful jets.  
Black holes raise major scientific questions about singularities, Hawking radiation, quantum gravity, and the preservation of information.
"""
