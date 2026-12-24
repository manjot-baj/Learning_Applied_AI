from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()

# model
model = ChatOpenAI(model="gpt-5.6-luna", temperature=0.1)

# parser
parser = JsonOutputParser()

# prompt
template = PromptTemplate(
    template="Give me 5 facts about {topic} \n {format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

# chain
chain = template | model | parser

# chain invoke
result = chain.invoke({"topic": "black hole"})
print(result)

# Output
{
    "facts": [
        "A black hole is a region of spacetime with gravity so strong that nothing, including light, can escape from within its event horizon.",
        "The boundary around a black hole beyond which escape is impossible is called the event horizon.",
        "Black holes can form when massive stars collapse at the end of their lives.",
        "The center of a black hole is theorized to contain a singularity, where matter is compressed to extreme density.",
        "Black holes can grow by absorbing matter and merging with other black holes.",
    ]
}
