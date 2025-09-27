# imageTo3D - Gemini AI Assistant Configuration

## Project Context
- **Name**: imageTo3D
- **Category**: Web Development
- **Difficulty**: intermediate
- **Tech Stack**: Python, ML

## Project Type Detection
**CRITICAL**: Before implementing any code changes, you MUST:
1. Analyze the project structure to identify the programming language
2. Look for key indicator files:
   - `package.json` → Node.js/JavaScript project
   - `requirements.txt`, `setup.py`, `pyproject.toml` → Python project
   - `pom.xml` → Java Maven project
   - `build.gradle` → Java Gradle project
   - `Cargo.toml` → Rust project
   - `go.mod` → Go project
3. Adapt your implementation approach based on the detected language
4. Use appropriate file extensions and naming conventions

## Code Generation Rules

### General Guidelines
1. Follow the existing code style and patterns in the project
2. Maintain backward compatibility unless explicitly refactoring
3. Add proper error handling and input validation
4. Include comprehensive comments for complex logic
5. Follow security best practices
6. Write testable code with clear separation of concerns
7. **ALWAYS detect project type first before implementing**

### Language-Specific Implementation Rules

#### Python Implementation Rules
- Use .py file extensions
- Follow PEP 8 style guidelines
- Use type hints for function parameters and returns
- Implement proper exception handling with try/except blocks
- Use virtual environments for dependencies
- Follow Pythonic conventions (list comprehensions, context managers)
- Use appropriate imports (from __future__ import annotations for forward references)
- Write docstrings for functions and classes
- Use pytest or unittest for testing
- Use flake8 or pylint for linting


### Technology-Specific Rules

#### Python Framework Rules
- Use appropriate frameworks (Django, Flask, FastAPI)
- Follow framework-specific conventions
- Use proper ORM patterns
- Implement proper middleware and decorators
- Use framework-specific testing utilities


### File Operations
- Always backup files before modifying them
- Preserve existing imports and dependencies
- Maintain proper file structure and organization
- Follow naming conventions used in the project
- Use correct file extensions for the detected language

### Security Guidelines
- Validate all user inputs
- Use parameterized queries for database operations
- Implement proper authentication and authorization
- Avoid hardcoding sensitive information
- Follow OWASP security guidelines

### Testing Requirements
- Write unit tests for new functions using the appropriate testing framework
- Include integration tests for API endpoints
- Ensure edge cases are covered
- Maintain test coverage above 80%
- Use language-specific testing tools (Jest for JS, pytest for Python, etc.)

### AI Analysis Context
No AI analysis data available

## Automation Rules
- **Non-interactive mode**: Always enabled for automated code generation
- **File writes**: Pre-authorized for this project
- **File operations**: Use file_editor tool instead of shell commands
- **Code analysis**: Use built-in analysis tools
- **Validation**: Focus on code quality over external tool execution
- **Project detection**: Always detect project type before validation

## Tool Configuration
- **Preferred tools**: file_editor, code_analysis, text_processing
- **Avoid tools**: run_shell_command, terminal, system_commands
- **File handling**: Direct file editing preferred over command-line operations

## Implementation Priorities
1. Project type detection (CRITICAL - must be done first)
2. Security fixes (High priority)
3. Error handling improvements (High priority)
4. Performance optimizations (Medium priority)
5. Code quality improvements (Medium priority)
6. Feature enhancements (Low priority)
