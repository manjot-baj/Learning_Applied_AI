from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema

from dotenv import load_dotenv

load_dotenv()

# model
model = ChatOpenAI(model="gpt-5.6-luna", temperature=0.1)

schema = [
    ResponseSchema(name="fact_1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template="Give 3 fact about {topic} \n {format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

chain = template | model | parser

result = chain.invoke({"topic": "black hole"})

print(result)

# Output
{
    "fact_1": "A black hole has such strong gravity that nothing, not even light, can escape from within its event horizon.",
    "fact_2": "The boundary surrounding a black hole is called the event horizon.",
    "fact_3": "Black holes can form when very massive stars collapse at the end of their lives.",
}
