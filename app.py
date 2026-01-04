from flask import Flask, request, jsonify, render_template, send_from_directory
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.agents import create_agent
from langchain.tools import tool

# .env 로드
load_dotenv()

# API 키 확인
# API 키 확인
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("경고: .env 파일에서 OPENAI_API_KEY를 찾을 수 없습니다. 시스템 환경 변수를 확인하세요.")
else:
    # 모든 공백 제거 (줄바꿈 포함)
    clean_key = "".join(api_key.split())
    os.environ["OPENAI_API_KEY"] = clean_key
    print(f"API Key loaded (length: {len(clean_key)})")

app = Flask(__name__)

# === 임베딩 & 벡터DB 초기화 (In-Memory) ===
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. PDF 로드
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "Genesis_2026.pdf")

if not os.path.exists(file_path):
    print(f"경고: 매뉴얼 파일이 없습니다: {file_path}")
    # 파일이 없을 경우 예외 처리보다는 로그를 남기고 빈 벡터 스토어로 시작하거나 종료
    # raise FileNotFoundError(f"매뉴얼 파일이 없습니다: {file_path}")
else:
    print("매뉴얼 로딩 및 임베딩 중... (서버 시작 시 약 10~20초 소요됩니다)")
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # 2. 문서 분할
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    splits = text_splitter.split_documents(docs)

    # 3. 임베딩 모델
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        dimensions=1536,
    )

    # 4. 벡터 저장소 생성 (In-Memory)
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings
    )
    print("매뉴얼 임베딩 완료!")

# === 검색 Tool 정의 ===
@tool(response_format="content_and_artifact")
def search_manual(query: str):
    """제네시스 차량 매뉴얼을 검색합니다. 차량 문제, 기능 사용법, 유지보수 정보 등을 찾을 때 사용하세요."""
    # 벡터 스토어가 초기화되지 않았을 경우 처리
    if 'vectorstore' not in globals():
         return "매뉴얼 데이터가 로드되지 않았습니다.", []

    # Retriever로 검색
    retrieved_docs = vectorstore.similarity_search(query, k=3)
    
    # 검색된 문서를 문자열로 포맷팅
    if not retrieved_docs:
        return "관련 정보를 찾을 수 없습니다.", []
    
    serialized = "\n\n".join(
        f"[페이지 {doc.metadata.get('page', 'N/A')}]\n{doc.page_content}"
        for doc in retrieved_docs
    )
    
    # content와 artifact(원본 문서) 모두 반환
    return serialized, retrieved_docs

# === LLM + Agent 설정 ===
model = ChatOpenAI(
    model="gpt-4o",
    temperature=0.2
)

tools = [search_manual]

prompt = (
    "당신은 현대자동차 제네시스 매뉴얼 전문가입니다.\n"
    "사용자의 질문에 친절하고 전문적으로 답변해주세요.\n"
    "특히 안전과 관련된 내용은 반드시 강조해서 설명해주세요.\n\n"
    "매뉴얼을 검색할 때는 search_manual 도구를 사용하세요."
)

agent = create_agent(model, tools, system_prompt=prompt)

# === 라우트 정의 ===

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    if not data or 'message' not in data:
        return jsonify({"detail": "메시지가 비어있습니다."}), 400
    
    user_msg = data['message'].strip()
    if not user_msg:
         return jsonify({"detail": "메시지가 비어있습니다."}), 400

    try:
        # 에이전트 실행
        result = agent.invoke({
            "messages": [{"role": "user", "content": user_msg}]
        })
        
        # 최종 답변 출력
        final_message = result["messages"][-1]
        return jsonify({"answer": final_message.content})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"detail": f"오류 발생: {str(e)}"}), 500

# === [중요] 기존 HTML의 이미지 경로 호환 라우트 ===
@app.route('/img/<path:filename>')
def serve_images(filename):
    """
    HTML에서 src="img/..." 로 요청하는 이미지를 
    static/img/ 폴더에서 찾아서 반환합니다.
    UI 코드 수정을 피하기 위한 호환성 라우트입니다.
    """
    return send_from_directory('static/img', filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
