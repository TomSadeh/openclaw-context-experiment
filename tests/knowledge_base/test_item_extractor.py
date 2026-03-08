"""Tests for KB item extraction — deterministic pass."""

import pytest

from clean_room_agent.knowledge_base.item_extractor import (
    ExtractedItem,
    _is_code_line,
    _is_prose_line,
    extract_items,
)


class TestIsCodeLine:
    def test_include_directive(self):
        assert _is_code_line('#include <stdio.h>') is True

    def test_define_directive(self):
        assert _is_code_line('#define MAXLINE 1000') is True

    def test_include_prose(self):
        assert _is_code_line('#include directive (A12.4); in addition...') is False

    def test_include_files_prose(self):
        assert _is_code_line('#include files may be nested') is False

    def test_function_call(self):
        assert _is_code_line('printf("hello, world\\n");') is True

    def test_declaration(self):
        assert _is_code_line('int fahr, Celsius;') is True

    def test_prose_with_semicolon(self):
        assert _is_code_line('to print this sequence of characters;') is False

    def test_em_dash_prose(self):
        assert _is_code_line('char character--a single byte') is False

    def test_close_brace(self):
        assert _is_code_line('}') is True

    def test_blank_line(self):
        assert _is_code_line('') is False


class TestIsProseLine:
    def test_english_sentence(self):
        assert _is_prose_line('The only way to learn a new programming language') is True

    def test_sentence_starting_with_if(self):
        assert _is_prose_line(
            'if true, the body is executed again. When the test becomes false'
        ) is True

    def test_code_if_statement(self):
        assert _is_prose_line('if (c == "\\n")') is False

    def test_blank_line(self):
        assert _is_prose_line('') is True

    def test_single_word(self):
        assert _is_prose_line('printf') is False

    def test_line_ending_semicolon(self):
        assert _is_prose_line('int x;') is False


class TestExtractItems:
    def test_empty_content(self):
        assert extract_items('') == []

    def test_prose_only(self):
        items = extract_items(
            'This is a paragraph about C programming.\n'
            'It has multiple lines of explanation.'
        )
        assert len(items) == 1
        assert items[0].item_type == 'explanation'
        assert items[0].confidence == 'deterministic'

    def test_complete_program(self):
        content = (
            'Here is a program:\n'
            '#include <stdio.h>\n'
            'main()\n'
            '{\n'
            'printf("hello");\n'
            '}\n'
            'This prints hello.'
        )
        items = extract_items(content)
        types = [i.item_type for i in items]
        assert 'complete_program' in types
        assert 'explanation' in types

    def test_function_definition_with_comment(self):
        content = (
            'Consider this function:\n'
            '/* squeeze: delete all c from s */\n'
            'void squeeze(char s[], int c)\n'
            '{\n'
            'int i, j;\n'
            'for (i = j = 0; s[i] != \'\\0\'; i++)\n'
            '    if (s[i] != c)\n'
            '        s[j++] = s[i];\n'
            's[j] = \'\\0\';\n'
            '}\n'
            'Each time a character is found it is copied.'
        )
        items = extract_items(content)
        func_items = [i for i in items if i.item_type == 'function_definition']
        assert len(func_items) == 1
        # The C comment should be part of the function, not separate
        assert '/* squeeze' in func_items[0].content
        assert func_items[0].confidence == 'deterministic'

    def test_no_gaps_or_overlaps(self):
        content = (
            'Introduction text here.\n'
            '#include <stdio.h>\n'
            'main()\n'
            '{\n'
            'printf("test");\n'
            '}\n'
            'Conclusion text here.'
        )
        items = extract_items(content)
        lines = content.split('\n')
        covered = set()
        for item in items:
            for l in range(item.start_line, item.end_line):
                assert l not in covered, f'Line {l} covered twice'
                covered.add(l)
        # All non-empty lines covered
        for l in range(len(lines)):
            if lines[l].strip():
                assert l in covered, f'Line {l} not covered: {lines[l]}'

    def test_include_followed_by_prose_not_code(self):
        """#include inside prose shouldn't start a code block."""
        content = (
            'The first line of the program,\n'
            '#include <stdio.h>\n'
            'tells the compiler to include information about the standard library.\n'
            'This line appears at the beginning of many source files.'
        )
        items = extract_items(content)
        # Should be a single explanation block, not code + explanation
        assert len(items) == 1
        assert items[0].item_type == 'explanation'
