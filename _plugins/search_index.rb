# frozen_string_literal: true

require "cgi"

module BlogSearch
  # Topic and related-post summaries only contain URLs, not the search flag.
  def search_urls(urls, allowed)
    Array(urls) & allowed
  end

  # Record the IDs Jekyll actually assigned, including suffixes on repeated headings.
  HEADING = /<h[1-6]\b[^>]*?\sid=["']([^"']+)["'][^>]*>(.*?)<\/h[1-6]>/im

  def search_index(html)
    source = html.to_s.gsub(/<(script|style)\b[^>]*>.*?<\/\1>/im, "")
    content = +""
    sections = []
    cursor = 0
    offset = 0

    source.scan(HEADING) do
      heading = Regexp.last_match
      body = search_text(source[cursor...heading.begin(0)])
      unless body.empty?
        content << body << " "
        # String offsets used by JavaScript count UTF-16 code units.
        offset += body.encode("UTF-16LE").bytesize / 2 + 1
      end
      sections << { "start" => offset, "id" => CGI.unescapeHTML(heading[1]),
                    "title" => search_text(heading[2]) }
      cursor = heading.begin(0)
    end
    content << search_text(source[cursor..])
    { "content" => content.strip, "sections" => sections }
  end

  private

  def search_text(fragment)
    # Preserve adjacency across Rouge's syntax tokens, e.g. obj.method().
    text = fragment.gsub(/<(?:br\b[^>]*|\/(?:h[1-6]|p|li|div|pre|th|td|tr|blockquote))>/i, " ")
                   .gsub(/<[^>]*>/, "")
    CGI.unescapeHTML(text.gsub("&nbsp;", " ")).gsub(/[[:space:]]+/, " ").strip
  end
end

Liquid::Template.register_filter(BlogSearch)
