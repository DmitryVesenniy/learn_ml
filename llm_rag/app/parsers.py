import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, SystemMessagePromptTemplate, \
    HumanMessagePromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from app.llm import llm


# Определяем схему данных
class Wine(BaseModel):
    name: str = Field(..., description="Название вина")
    manufacturer: str = Field(..., description="Поизводитель")
    tags: list[str] = Field(..., description="Список тегов или видов")


class WineInfo(BaseModel):
    wines: list[Wine] = Field(..., description="Список вин")


def parser_example():
    # Создаём парсер
    output_parser = PydanticOutputParser(pydantic_object=WineInfo)
    format_instructions = output_parser.get_format_instructions()

    # Шаблон промпта
    prompt = PromptTemplate(
        template=(
            "Ответь на вопрос в требуемом формате.\n"
            "{format_instructions}\n"
            "Вопрос: {user_question}\nОтвет:"
        ),
        input_variables=["user_question"],
        partial_variables={"format_instructions": format_instructions},
    )


    # цепочка
    chain = prompt | llm | output_parser

    # Запуск
    result = chain.invoke({"user_question": "Какое вино лучше всего подойдет для пасты карбонары, учитывай местожительства пользователя: Беларусь"})
    print(type(result)) # <class '__main__.WineInfo'>
    print(result) # wines=[Wine(name='Fontana Candida Frascati DOC', manufacturer='Fontana Candida', tags=['белое', 'сухое', 'Италия', 'Лацио', 'Frascati', 'для карбонары', 'классическое сочетание']), Wine(name='Ruffino Orvieto Classico DOC', manufacturer='Ruffino', tags=['белое', 'сухое', 'Италия', 'Умбрия', 'Orvieto', 'для карбонары']), Wine(name='Bolla Soave Classico DOC', manufacturer='Bolla', tags=['белое', 'сухое', 'Италия', 'Венето', 'Soave', 'минеральное', 'для карбонары']), Wine(name='Cavit Pinot Grigio delle Venezie DOC', manufacturer='Cavit', tags=['белое', 'сухое', 'Италия', 'Трентино-Альто-Адидже', 'Pinot Grigio', 'свежое', 'для карбонары']), Wine(name='Zonin Prosecco DOC Brut', manufacturer='Zonin 1821', tags=['игристое', 'брют', 'Италия', 'Венето', 'Prosecco', 'для карбонары']), Wine(name='Argiolas Costamolino Vermentino di Sardegna DOC', manufacturer='Argiolas', tags=['белое', 'сухое', 'Италия', 'Сардиния', 'Vermentino', 'ароматное', 'для карбонары'])]


def with_structured_output():
    structured_llm = llm.with_structured_output(WineInfo)

    chat_template = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template("Ты — опытный сомелье."),
        HumanMessagePromptTemplate.from_template("Подбери вино жителя страны: \"{country}\" \n для \"{input_text}\"")
    ])

    chain = chat_template | structured_llm
    result = chain.invoke({"country": "США", "input_text": "мужчины срединх лет, с высоким достатком"})

    print(type(result))  # <class '__main__.Profile'>
    print(result)  # Алексей Петрович
    print(result.wines)  # 37


if __name__ == "__main__":
    # print("########## parser_example: ")
    # parser_example()

    print("########## with_structured_output: ")
    with_structured_output()
