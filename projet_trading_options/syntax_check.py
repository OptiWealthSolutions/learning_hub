import os
import ast
import json

def check_syntax():
    has_error = False
    
    # 1. Check Python files
    for root, _, files in os.walk('.'):
        if '.venv' in root:
            continue
        for file in files:
            if file.endswith('.py'):
                path = os.path.join(root, file)
                with open(path, 'r', encoding='utf-8') as f:
                    code = f.read()
                try:
                    ast.parse(code)
                except SyntaxError as e:
                    print(f"SyntaxError in {path}: {e}")
                    has_error = True
                    
            elif file.endswith('.ipynb'):
                path = os.path.join(root, file)
                with open(path, 'r', encoding='utf-8') as f:
                    try:
                        nb = json.load(f)
                    except json.JSONDecodeError as e:
                        print(f"JSONDecodeError in {path}: {e}")
                        has_error = True
                        continue
                        
                for i, cell in enumerate(nb.get('cells', [])):
                    if cell.get('cell_type') == 'code':
                        code = "".join(cell.get('source', []))
                        try:
                            ast.parse(code)
                        except SyntaxError as e:
                            print(f"SyntaxError in {path} (Cell {i+1}): {e}")
                            has_error = True
                            
    if not has_error:
        print("All files parsed successfully. No SyntaxErrors found.")
    else:
        print("Found errors.")

if __name__ == "__main__":
    check_syntax()
