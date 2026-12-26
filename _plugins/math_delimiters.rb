# frozen_string_literal: true

require "kramdown-parser-gfm"

module Kramdown
  module Parser
    # Reuse Kramdown's math nodes, so quoted code, raw HTML and $$ remain intact.
    # GFM would otherwise consume \( and \[ as punctuation escapes.
    class MathGFM < GFM
      def initialize(source, options)
        super
        @block_parsers.insert(@block_parsers.index(:block_math), :tex_display)
        @span_parsers.insert(@span_parsers.index(:inline_math), :tex_inline)
      end

      # parse_block_math expects captures for escape, TeX body and line ending.
      define_parser(:tex_display, /^#{OPT_SPACE}(\\)?\\\[(.*?)\\\](\s*?\n)?/m,
                    nil, "parse_block_math")
      define_parser(:tex_inline, /\\\((.*?)\\\)/m, '\\\\', "parse_inline_math")
    end
  end
end
