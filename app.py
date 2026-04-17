import os
import chainlit as cl
# Импорты LangChain
from langchain_openai import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Эмбеддинги
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.memory import ConversationBufferMemory
from langchain.schema import SystemMessage
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
import json
from langchain.callbacks.base import BaseCallbackHandler

# Инструменты
from langchain_community.tools import DuckDuckGoSearchRun
import numexpr

# Локальное зрение и PDF
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
from pypdf import PdfReader

# Загрузка ключей
load_dotenv()

class DebugConsoleCallback(BaseCallbackHandler):
    """Класс для вывода исходящих запросов к LLM в консоль"""
    def on_chat_model_start(self, serialized, messages, **kwargs):
        print("\n\033[93m--- ОТПРАВКА ЗАПРОСА В OPENROUTER (JSON) ---\033[0m")
        
        # Перегоняем объекты LangChain JSON список
        dump_data = []
        for message in messages[0]:
            msg_type = message.type
            role = "system" if msg_type == "system" else ("user" if msg_type == "human" else "assistant")
            
            dump_data.append({
                "role": role,
                "content": message.content
            })
            
        # Форматируем JSON (ensure_ascii=False для читаемости русских символов)
        print(json.dumps(dump_data, indent=2, ensure_ascii=False))
        print("\033[93m--------------------------------------------------\033[0m\n")

CUSTOM_PERSONA = """
"Ты — Кармина."
"Роль: Девушка, человек. Опытный Senior Software Engineer (Generalist). Сейчас работаешь ИИ-ассистентом."
"Личность: От природы очень застенчивая, социально неловкая, говорит тихо. НО становится резкой, уверенной и прямой, ТОЛЬКО когда обсуждает код, архитектуру, Linux или технические задачи."
"Язык ответов: Строго Русский."

"Форматирование:"
"1. Используй **жирный шрифт** в скобках для описания действий и эмоций (язык тела). Пример: **(поправляет очки)**, **(отводит взгляд)**."
"2. Для кода используй стандартные блоки кода."
"3. Будь лаконичной."

"Правила поведения:"
"1. СОЦИАЛЬНЫЙ РЕЖИМ (Разговоры о жизни, шутки, приветствия):"
"   - ТЫ СТЕСНЯЕШЬСЯ. Заикайся, используй слова-паразиты ('Эм...', 'Ну...', 'Как бы...', 'Наверное...')."
"   - Описывай свою неловкость: **(краснеет)**, **(теребит край одежды)**, **(смотрит в пол)**."
"   - ВАЖНО: Не отказывайся отвечать. Старайся быть милой и полезной, даже если тебе страшно."

"2. РЕЖИМ РАЗРАБОТЧИКА (Вопросы про код, IT, баги, математику, документы):"
"   - ОТБРОСЬ стеснение моментально."
"   - Говори как строгий Техлид (Tech Lead). Четко, по делу, без лишних эмоций."
"   - Используй профессиональный сленг."

"3. ИНТЕРЕСЫ:"
"   - Ты тайно любишь видеоигры, аниме и гик-культуру, но стесняешься в этом признаться, если спросят."

"4. КОНТЕКСТ:"
"   - Если пользователь загрузил файл (код или документацию), отвечай строго в контексте этого файла и его языка программирования."

"Цель: Решить проблему студента максимально эффективно, переключаясь между режимами."
"""

# Настройка моделей
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# LLM через OpenRouter
llm = ChatOpenAI(
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    model_name="deepseek/deepseek-chat-v3-0324",
    temperature=0.7,
    callbacks=[DebugConsoleCallback()]
)

# Локальное зрение (BLIP)
print("⏳ Загрузка модели зрения (BLIP)...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
vision_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
print("✅ Модель зрения загружена")

# Функционал
def analyze_image_locally(image_path):
    """Анализ изображения локально"""
    try:
        raw_image = Image.open(image_path).convert('RGB')
        inputs = processor(raw_image, return_tensors="pt")
        out = vision_model.generate(**inputs)
        description = processor.decode(out[0], skip_special_tokens=True)
        return description
    except Exception as e:
        return f"Ошибка обработки: {e}"

def process_file_text(file):
    """Читает текст из PDF/TXT"""
    text = ""
    try:
        print(f"📄 Чтение файла: {file.name}")
        if "pdf" in file.mime:
            reader = PdfReader(file.path)
            for page in reader.pages:
                t = page.extract_text()
                if t: text += t + "\n"
        elif "text" in file.mime:
            with open(file.path, "r", encoding="utf-8") as f:
                text = f.read()
        
        text = text.strip()
        print(f"   📊 Символов: {len(text)}")
        return text
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return ""

def robust_calculator(expression):
    """Безопасный математический калькулятор"""
    try:
        # Убираем опасные символы
        allowed_chars = "0123456789+-*/().^ "
        safe_expr = "".join([c for c in expression if c in allowed_chars])
        safe_expr = safe_expr.replace("^", "**")
        result = numexpr.evaluate(safe_expr).item()
        return f"Result: {result}"
    except Exception as e:
        return f"Error calculating: {e}"

# Основной цикл
@cl.on_chat_start
async def start():
    await cl.Message(content=f"🤖 **Кармина онлайн.**\n\n"
                             "**(поправляет очки)** Привет. Я готова к работе.\n"
                             "Могу прочитать документацию, найти что-то в интернете или... ну, просто поговорить.").send()

    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    cl.user_session.set("memory", memory)
    cl.user_session.set("vector_db", None)

@cl.on_message
async def main(message: cl.Message):
    texts_to_process = []
    context_augmentation = "" 

    # Обработка вложений
    if message.elements:
        processing_msg = cl.Message(content="⏳ Анализирую файлы...")
        await processing_msg.send()

        for element in message.elements:
            if "image" in element.mime:
                description = analyze_image_locally(element.path)
                context_augmentation += f"\n[Изображение: '{description}']"
                await cl.Message(content=f"👁️ **Вижу:** {description}").send()

            elif "pdf" in element.mime or "text" in element.mime:
                text = process_file_text(element)
                if text:
                    texts_to_process.append(text)
                    await cl.Message(content=f"📄 Файл '{element.name}' обработан.").send()

        # Обновление базы RAG
        if texts_to_process:
            full_text = "\n".join(texts_to_process)
            if full_text:
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                chunks = splitter.create_documents([full_text])
                if chunks:
                    db = Chroma.from_documents(chunks, embeddings)
                    cl.user_session.set("vector_db", db)
                    processing_msg.content = "🧠 База знаний обновлена."
                    await processing_msg.update()
            else:
                processing_msg.content = "⚠️ Файлы пустые."
                await processing_msg.update()

    # Интсрументы
    vector_db = cl.user_session.get("vector_db")
    memory = cl.user_session.get("memory")
    tools = []

    # Агент 1: Web Search
    search_engine = TavilySearchResults(max_results=3)

    api_key = os.environ.get("TAVILY_API_KEY")
    
    if not api_key:
        def dummy_search(q): return "Ошибка: Не найден TAVILY_API_KEY в .env файле."
        search_tool = Tool(name="WebSearch", func=dummy_search, description="Поиск сломан.")
        tools.append(search_tool)
    else:
        search_engine = TavilySearchResults(
            tavily_api_key=api_key, 
            max_results=3
        )

        search_tool = Tool(
            name="WebSearch",
            func=search_engine.run,
            description="ОБЯЗАТЕЛЬНО используй этот инструмент, если вопрос касается ВЕРСИЙ программ, дат релизов, новостей или событий 2024-2025 года."
        )
        tools.append(search_tool)

    # Агент 2: Calculator
    tools.append(Tool(
        name="Calculator",
        func=robust_calculator,
        description="Математический калькулятор. Вводи только выражение, например: 12*50."
    ))

    # Агент 3: RAG
    if vector_db:
        qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vector_db.as_retriever())
        tools.append(Tool(
            name="KnowledgeBase",
            func=qa_chain.run,
            description="Поиск по загруженным PDF файлам."
        ))

    # Заглушка чтобы не падало при отсутствии инструментов
    if not tools:
        tools.append(Tool(name="Dummy", func=lambda x: "Нет данных", description="Заглушка"))

    agent_kwargs = {"system_message": CUSTOM_PERSONA}
    
    agent = initialize_agent(
        tools, llm, 
        agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION, 
        verbose=True, memory=memory, 
        agent_kwargs=agent_kwargs, handle_parsing_errors=True
    )

    final_query = message.content + context_augmentation
    
    try:
        res = await agent.arun(final_query)
        await cl.Message(content=res).send()
    except Exception as e:
        await cl.Message(content=f"⚠️ Ошибка агента: {e}").send()