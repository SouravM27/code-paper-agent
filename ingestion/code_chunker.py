import hashlib
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel
import tree_sitter_python as tspython
from tree_sitter import Language, Parser


class CodeChunk(BaseModel):
    chunk_id: str
    content: str
    file_path: str
    symbol_name: str
    node_type: str
    start_line: int
    end_line: int
    language: str = "python"


class ASTCodeChunker:
    def __init__(self, max_chars: int = 2000):
        self.max_chars = max_chars
        self.parser = Parser(Language(tspython.language()))

    @staticmethod
    def _make_id(file_path: str, symbol: str, start_line: int, text: str) -> str:
        digest = hashlib.sha256(f"{file_path}:{symbol}:{start_line}:{text}".encode("utf-8")).hexdigest()
        return digest[:32]

    @staticmethod
    def _get_node_name(node) -> str:
        # Handle decorated definitions by inspecting the inner class/function node
        target = node
        if node.type == "decorated_definition":
            for child in node.children:
                if child.type in ("function_definition", "class_definition"):
                    target = child
                    break
        name_node = target.child_by_field_name("name")
        return name_node.text.decode("utf-8") if name_node else "anonymous"

    def _extract_class_chunks(
        self, class_node, source_bytes: bytes, rel_path: str
    ) -> List[CodeChunk]:
        """Splits an oversized class into header + individual methods with class context."""
        full_text = source_bytes[class_node.start_byte : class_node.end_byte].decode("utf-8", errors="replace")
        class_name = self._get_node_name(class_node)
        start_line = class_node.start_point[0] + 1
        end_line = class_node.end_point[0] + 1

        if len(full_text) <= self.max_chars:
            return [
                CodeChunk(
                    chunk_id=self._make_id(rel_path, class_name, start_line, full_text),
                    content=full_text,
                    file_path=rel_path,
                    symbol_name=class_name,
                    node_type="class",
                    start_line=start_line,
                    end_line=end_line,
                )
            ]

        # Unwrap decorated class if needed
        inner_class = class_node
        if class_node.type == "decorated_definition":
            for child in class_node.children:
                if child.type == "class_definition":
                    inner_class = child
                    break

        body_node = inner_class.child_by_field_name("body")
        if not body_node:
            return []

        # Grab class signature (everything before the class body block)
        class_header = source_bytes[class_node.start_byte : body_node.start_byte].decode(
            "utf-8", errors="replace"
        ).strip()

        chunks: List[CodeChunk] = []
        for child in body_node.children:
            if child.type in ("function_definition", "decorated_definition"):
                method_name = self._get_node_name(child)
                qualified_name = f"{class_name}.{method_name}"
                method_text = source_bytes[child.start_byte : child.end_byte].decode(
                    "utf-8", errors="replace"
                )
                m_start = child.start_point[0] + 1
                m_end = child.end_point[0] + 1

                # Prepend class signature so the method retains structural context
                contextualized_code = f"# Context: {class_header}\n{method_text}"
                chunks.append(
                    CodeChunk(
                        chunk_id=self._make_id(rel_path, qualified_name, m_start, contextualized_code),
                        content=contextualized_code,
                        file_path=rel_path,
                        symbol_name=qualified_name,
                        node_type="method",
                        start_line=m_start,
                        end_line=m_end,
                    )
                )
        return chunks

    def chunk_file(self, file_path: Path, repo_root: Path) -> List[CodeChunk]:
        source_bytes = file_path.read_bytes()
        tree = self.parser.parse(source_bytes)
        rel_path = file_path.relative_to(repo_root).as_posix()
        chunks: List[CodeChunk] = []

        for node in tree.root_node.children:
            actual_type = node.type
            if node.type == "decorated_definition":
                for child in node.children:
                    if child.type in ("function_definition", "class_definition"):
                        actual_type = child.type
                        break

            if actual_type == "function_definition":
                func_name = self._get_node_name(node)
                text = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
                s_line = node.start_point[0] + 1
                e_line = node.end_point[0] + 1
                chunks.append(
                    CodeChunk(
                        chunk_id=self._make_id(rel_path, func_name, s_line, text),
                        content=text,
                        file_path=rel_path,
                        symbol_name=func_name,
                        node_type="function",
                        start_line=s_line,
                        end_line=e_line,
                    )
                )
            elif actual_type == "class_definition":
                chunks.extend(self._extract_class_chunks(node, source_bytes, rel_path))

        # Fallback for script-style files with no top-level functions or classes
        if not chunks and source_bytes.strip():
            text = source_bytes.decode("utf-8", errors="replace")
            total_lines = len(text.splitlines())
            chunks.append(
                CodeChunk(
                    chunk_id=self._make_id(rel_path, "module", 1, text[: self.max_chars]),
                    content=text[: self.max_chars],
                    file_path=rel_path,
                    symbol_name="module",
                    node_type="module",
                    start_line=1,
                    end_line=total_lines,
                )
            )

        return chunks

    def chunk_repository(self, repo_path: str, ignore_dirs: Optional[set] = None) -> List[CodeChunk]:
        ignore = ignore_dirs or {".git", ".venv", "venv", "__pycache__", "tests", "build", "dist"}
        root = Path(repo_path)
        all_chunks: List[CodeChunk] = []

        for py_file in root.rglob("*.py"):
            if any(part in ignore for part in py_file.parts):
                continue
            all_chunks.extend(self.chunk_file(py_file, root))

        return all_chunks