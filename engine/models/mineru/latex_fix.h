// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Clean-up of the LaTeX the page model writes for formulas, and of the inline formulas inside text. Ports of the
// post_process modules of mineru-vl-utils (OpenDataLab, Apache-2.0): equation_delimeters, equation_left_right,
// equation_double_subscript, equation_fix_eqqcolon, equation_big, equation_leq, equation_unbalanced_braces,
// text_display2inline, text_inline_spacing, text_move_underscores_outside.
#pragma once

#include <string>

namespace tona::mineru {

// The whole chain applied to the content of an equation block, in the order of mineru-vl-utils.
std::string fix_equation(const std::string& latex);

// Adds \left. or \right. where a \left or \right has no partner (inside \begin{array} cells too).
std::string fix_left_right(const std::string& latex);

// The chain applied to the content of a text block: \[ x \] to \( x \) (except number ranges), a space after
// \times and similar macros followed by a letter, and "___" blanks moved out of formulas.
std::string fix_text_formulas(const std::string& text);

}  // namespace tona::mineru
