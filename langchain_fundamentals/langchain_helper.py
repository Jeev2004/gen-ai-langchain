import langchain
from secret_key import groq_api_key
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_groq import ChatGroq
from langchain.chains import SequentialChain

# In order to get multiple outputs (Restraunt name and menu items) we use Sequential Chain
llm = ChatGroq(
    groq_api_key=groq_api_key,
    temperature=0.7,
    model="llama-3.3-70b-versatile"
)



def generate_restaurant_name(cuisine):
    prompt_name = PromptTemplate(
        input=['cusine'],
        template="Suggest one fancy restaurant name for {cusine} food",
    )
    name_chain = LLMChain(llm=llm, prompt=prompt_name, output_key="restaurant_name")


    prompt_menu = PromptTemplate(
        input=['restaurant_name'],
        template="Suggest some menu items for {restaurant_name}. Return it as a comma separated list",
    )
    menu_items_chain = LLMChain(llm=llm, prompt=prompt_menu, output_key="menu_items")

    chain = SequentialChain(
        chains = [name_chain, menu_items_chain],
        input_variables = ['cusine'],
        output_variables = ['restaurant_name', 'menu_items']
        )
    response = chain({'cusine': cuisine})
    return response

if __name__ == "__main__":
    print(generate_restaurant_name("Italian"))