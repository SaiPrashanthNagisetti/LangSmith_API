import os
from pdb import run
from typing import Dict, List, Optional, Any, Tuple
import uuid

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
from langsmith.run_helpers import get_current_run_tree # This is the function we now importfrom langsmith import traceable
from langsmith import tracing_context


# Keep your existing config interface
from src.config import PDF_PATH, EMBED_MODEL, LLM_MODEL, CHROMA_DB_DIR, get_prompts
from src.langsmith_setup import LangSmithTracingManager, load_maskers

from langsmith import traceable 
# --- RAGSystem ---

class RAGSystem:
    """Simple RAG system with LangSmith tracing and prompt ops."""

    def __init__(self):
        self.index: Optional[VectorStoreIndex] = None
        self.local_prompts = get_prompts() # Load from config
        self.pulled_prompts: Dict[str, Any] = {} # Will be loaded from LangSmith
        self.manager: LangSmithTracingManager = LangSmithTracingManager()
           # maskers=load_maskers()
       # )

     # New Helper: This is the function we will call once from main()
    def start_chat(self, top_k: int, prompt_key: str):
        """Prepares session ID and calls the traceable wrapper."""
        import uuid # Ensure uuid is imported at the top of rag_system.py
        
        session_id = str(uuid.uuid4())
        
        with tracing_context(
            client=self.manager.client,
            metadata={
                "session_id": session_id,
                "top_k": top_k,
                "prompt_key": prompt_key,
            },
            tags=["chat", "multi-turn", f"session:{session_id}"],
            ):
        # Call the decorated function with all necessary parameters
                self._traceable_chat_session(top_k, prompt_key)   

    @traceable(run_type="chain", name="initialize_rag")
    def initialize(self):
        """Initialize the RAG system: sync/pull prompts, LLM/embeddings, index."""
        
       
        print("=Syncing local prompts to LangSmith...")
        self.manager.sync_prompts_to_langsmith(self.local_prompts)

        print("=Fetching prompts from LangSmith (fallback to local)...")
        pulled = self.manager.get_all_prompts_from_langsmith()
        if pulled:
            self.pulled_prompts = pulled
        
        if not self.pulled_prompts:
            print("WARNING: Using local prompts as fallback")

        # Setup LLM and embeddings (Ollama via llamaIndex)
        Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL(), request_timeout=120)
        Settings.llm = Ollama(model=LLM_MODEL(), request_timeout=120)
        
        # Load documents
        pdf_path = PDF_PATH()
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        docs = SimpleDirectoryReader(input_files=[pdf_path]).load_data()

        # Setup vector store (Chroma)
        chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR())
        collection = chroma_client.get_or_create_collection(name="kyc_collection")
        vector_store = ChromaVectorStore(chroma_collection=collection)
        
        # Build Index
        self.index = VectorStoreIndex.from_documents(docs, vector_store=vector_store)

    # --- Prompt Formatting ---

    def _format_prompt(self, context: str, question: str, prompt_key: str = "chat") -> str:
        """Format prompt with context and {query} placeholders."""
        
        prompt = self.pulled_prompts.get(prompt_key) or self.local_prompts.get(prompt_key)
        
        print(f"\n[DEBUG] Formatting prompt '{prompt_key}'")
        print(f"[DEBUG] Prompt type: {type(prompt)}")
        
        if hasattr(prompt, "invoke"): # LangChain PromptTemplate/ChatPromptTemplate
            try:
                # Try with 'context' and 'query' parameters
                hydrated = prompt.invoke({"context": context, "query": question})
                final_prompt = str(hydrated)
                
                # If the result is too short, the variables weren't substituted
                if len(final_prompt) < 200:
                    print(f"[DEBUG] WARNING: Formatted prompt too short ({len(final_prompt)} chars)")
                    print(f"[DEBUG] Prompt template: {prompt.template if hasattr(prompt, 'template') else 'N/A'}")
                    # Try alternative variable names
                    try:
                        hydrated = prompt.invoke({"input": f"Context: {context}\n\nQuestion: {question}"})
                        final_prompt = str(hydrated)
                    except:
                        pass
                
                print(f"[DEBUG] Formatted prompt length: {len(final_prompt)}")
                print(f"[DEBUG] Formatted prompt preview: {final_prompt[:300]}")
                return final_prompt
            except Exception as e:
                print(f"[DEBUG] Error invoking prompt: {e}")
                pass 
        
        # Fallback: treat as simple string template
        text = str(prompt)
        text = text.replace("{context}", context).replace("{query}", question)
        text = text.replace("{input}", f"Context: {context}\n\nQuestion: {question}")
        
        print(f"[DEBUG] Formatted prompt length: {len(text)}")
        print(f"[DEBUG] Formatted prompt preview: {text[:300]}")
        return text

    # --- Decorated Helpers (optional nested runs) ---

    @traceable(run_type="retriever", name="retrieve_nodes", tags=["rag"])
    def _retrieve(self, question: str, top_k: int) -> list:
        """Retrieve relevant nodes for a question."""
        retriever = self.index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(question)
        
        # Filter out low-relevance results (similarity threshold)
        # Only keep nodes with score > 0.5 (on scale of 0-1)
        relevant_nodes = []
        for node in nodes:
            score = node.score if hasattr(node, 'score') else None
            if score is None or score > 0.5:  # Keep if no score or score is high enough
                relevant_nodes.append(node)
            else:
                print(f"[DEBUG] Filtered out low-relevance chunk (score: {score})")
        
        if not relevant_nodes and nodes:
            print(f"[DEBUG] WARNING: All retrieved chunks filtered out (too low similarity)")
        
        return relevant_nodes

    @traceable(run_type="llm", name="generate_answer", tags=["rag"])
    def _generate(self, prompt: str) -> str:
        """Generate an answer from a prompt using the configured LLM."""
        response = Settings.llm.complete(prompt)
        
        print("[DEBUG] Ollama raw response:", response.raw)

        answer = response.text.strip()


        tokens_in = tokens_out = total_tokens = None

        # Log token usage if available
        if hasattr(response, 'raw') and response.raw:
            raw = response.raw
            if isinstance(raw, dict):
                tokens_in = raw.get('prompt_eval_count', 0)
                tokens_out = raw.get('eval_count', 0)
                total_tokens = raw.get('total_tokens', tokens_in + tokens_out)
                print(f"[DEBUG] Tokens - Input: {tokens_in}, Output: {tokens_out}, Total: {total_tokens}")
        # --- Attach tokens to the current LangSmith run ---
        current = get_current_run_tree()
        if current is not None and total_tokens is not None:
            try:
            # Assumes self.manager.client is your LangSmith client
                self.manager.client.update_run(
                    run_id=current.id,
                    outputs={"text": answer},
                 # 1) Store raw Ollama counts as metadata (visible in Metadata tab)
                    metadata={
                        "ollama_prompt_eval_count": tokens_in,
                        "ollama_eval_count": tokens_out,
                        "ollama_total_tokens": total_tokens,
                    },
                # 2) Provide a standardized usage block so the UI
                #    can show tokens similar to OpenAI runs
                    usage={
                        "prompt_tokens": tokens_in,
                        "completion_tokens": tokens_out,
                        "total_tokens": total_tokens,
                    },
                )
            except Exception as e:
                print(f"[WARN] Failed to update run with token usage: {e}")        
        
        return response.text.strip()

    # --- Single-turn query entrypoint ---

    #@traceable(run_type="chain", name="chat_turn", tags=["chat"])
    def answer_one_turn(self, question: str, top_k: int = 3, prompt_key: str = "chat") -> str:
        """Handle a single chat turn (retrieval + generation) with tracing."""
        if not self.index:
            raise RuntimeError("System not initialized. Call initialize() first.")
        
        nodes = self._retrieve(question, top_k)
        context = "\n".join([node.get_content() for node in nodes])
        
        # Debug: show what was retrieved
        print(f"\n[DEBUG] Retrieved {len(nodes)} chunks for: '{question}'")
        if context:
            print(f"[DEBUG] Context length: {len(context)} chars")
            print(f"[DEBUG] Context preview: {context[:200]}...")
        else:
            print("[DEBUG] WARNING: No context retrieved!")
        
        prompt = self._format_prompt(context, question, prompt_key)
        answer = self._generate(prompt)
        return answer
    
   
    @traceable(
        run_type="chain", 
        name="full_chat_session", 
        # Pass session_id in tags for easy searching
        tags=["chat", "multi-turn"],
    )
    def _traceable_chat_session(self, top_k: int, prompt_key: str):
        """Interactive chat mode (entire session runs as one trace)."""
        
        #session_id = str(uuid.uuid4())

        #run = get_current_run_tree()
        #if run:
        #    self.manager.client.update_run(
         #       run_id=run.id,
          #      metadata={
           #         "session_id": session_id,
            #        "top_k": top_k,
             #       "prompt_key": prompt_key,
              #  },
               # tags=["chat", "multi-turn", f"session:{session_id}"],
            #)
       # print(f"[SESSION] {session_id}")

        #print(f"[SESSION] Starting new chat session with ID: {session_id}")
        print("\nChat mode. Type 'exit' to quit.\n")
        
        # The session ID and metadata are now guaranteed to be in the run object
        
        turn = 1
        while True:
           # try:
            question = input(f"You ({turn}): ").strip()
            # ... (rest of the input and execution loop remains the same) ...
            
            try:
                turn += 1
                #masked_question = self.manager._mask_text(question)
                answer = self.answer_one_turn(question, top_k, prompt_key)
                #masked_question = self.manager.ls_anonymizer(
                #    question, path="chat.input"
                #)

                #answer = self.answer_one_turn(
                #    masked_question, top_k, prompt_key
                #)
                print(f"Assistant: {answer}\n")
            except Exception as e:
                turn -= 1
                print(f"Error: {e}\n")
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

    '''
    # --- Per-Turn chat handler (decorated) ---
    @traceable(run_type="chain", name="full_chat_session", tags=["chat"])
    def chat(self, top_k: int = 3, prompt_key: str = "chat"):
        """Interactive chat mode (entire session runs as one trace)."""
        

         # 1. GENERATE UNIQUE SESSION ID
        session_id = str(uuid.uuid4())
        print(f"[SESSION] Starting new chat session with ID: {session_id}")
    
         # 2. UPDATE RUN (MUST BE DONE ONCE, OUTSIDE THE LOOP)
        current_run_tree = get_current_run_tree() 
    
        if current_run_tree:
            try:
                # Use client.update_run to safely inject the session_id into metadata and tags.
                # This ensures all nested runs (_retrieve, _generate) inherit the session_id tag.
                metadata_dict = {
                    "session_id": session_id,
                    "top_k": top_k,
                    "prompt_key": prompt_key
                }

                self.manager.client.update_run(
                    run_id=current_run_tree.id,
                    metadata=metadata_dict, # <-- Use the clean dictionary
                    tags=["chat", f"session_id:{session_id}"] # Tags already work!
                )
            except Exception as e:
            # Log failure, but don't crash the entire chat session
                print(f"[WARN] Failed to update run metadata/tags via client: {e}") 

        print("\nChat mode. Type 'exit' to quit.\n")
        turn = 1
        while True:
            try:
            # Input logic
                question = input(f"You ({turn}): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if question.lower() in ("exit", "quit", "q") or not question:
                break
        
            try:
                # The session ID update logic is GONE from here
            
                # 3. EXECUTION
                #masked_question = self.manager._mask_text(question)
            
                # answer_one_turn is called, which executes retrieval/generation as nested runs
                answer = self.answer_one_turn(question, top_k, prompt_key)
            
                print(f"Assistant: {answer}\n")
                turn += 1
            except Exception as e:
                print(f"Error: {e}\n")
                '''