# frozen_string_literal: true
require "cgi"

module Jekyll
  # The first paragraph under each named heading is also the graph definition.
  class KnowledgeIndex < Generator
    priority :low

    def generate(site)
      subjects = site.data.fetch("disciplines").transform_values { |title| { "title" => title, "chapters" => [] } }
      docs = site.collections.fetch("knowledge").docs.sort_by { |d| [d.data["subject"], d.data["number"]] }
      chapters = {}
      terms = {}
      docs.each do |doc|
        key = doc.basename_without_ext
        data = doc.data
        subject = data.fetch("subject")
        raise "Unknown knowledge subject: #{subject}" unless subjects.key?(subject)
        raise "Duplicate chapter #{key}" if chapters.key?(key)
        data["chapter_key"] = key
        entries = data["entries"] = []
        links = data.fetch("connections", {})
        doc.content.scan(/^## (.+?) \{#([a-z]+\d+)\}\r?\n\r?\n([^\r\n]+)/) do |title, id, definition|
          raise "Duplicate term #{id}" if terms.key?(id)
          aliases, related, examples, parent = links.fetch(id)
          entries << { "id" => id, "title" => title }
          terms[id] = { "title" => title, "definition" => CGI.unescapeHTML(definition),
                        "chapter" => key, "examples" => Array(examples), "parent" => parent, "aliases" => aliases, "related" => related.uniq }
        end
        raise "Check headings and connections for #{key}" if entries.empty? || links.size != entries.size
        if data.key?("thread") || data.key?("question")
          raise "Missing question or thread for #{key}" if data["question"].to_s.strip.empty? || !data["thread"].is_a?(Array) || data["thread"].empty?
          data["story"] = data["thread"].map do |id, body|
            raise "Invalid step #{key} -> #{id}" unless terms.dig(id, "chapter") == key && !body.to_s.strip.empty?
            { "id" => id, "title" => terms[id]["title"], "body" => body }
          end
        end
        chapters[key] = { "title" => data.fetch("title"), "subject" => subject,
                          "question" => data["question"], "path" => Array(data["thread"]).map(&:first),
                          "url" => doc.url, "featured" => !!data["featured"], "terms" => entries.map { |e| e["id"] } }
        subjects[subject]["chapters"] << key
      end
      docs.group_by { |doc| doc.data["subject"] }.each_value do |group|
        group.each_cons(2) do |left, right|
          left.data["next_lesson"] = chapters.fetch(right.data["chapter_key"])
          right.data["prev_lesson"] = chapters.fetch(left.data["chapter_key"])
        end
      end
      terms.each do |id, term|
        if term["parent"] && (!term["related"].include?(term["parent"]) || !terms.key?(term["parent"]))
          raise "Missing parent for #{id}"
        end
        term["related"].each do |other|
          raise "Check related term #{id} -> #{other}" if other == id || !terms.key?(other)
          links = terms[other]["related"]
          links << id unless links.include?(id)
        end
      end
      site.data["concept_index"] = { "subjects" => subjects, "redirects" => site.data.fetch("books"),
                                      "chapters" => chapters, "terms" => terms }
    end
  end
end

# AutoPages uses a shared page size for every category. Regroup just the
# Learning posts after sorting, keeping obsolete page URLs as redirects.
Jekyll::Hooks.register :site, :pre_render do |site|
  pages = site.pages.select { |p| p.data.dig("autopages", "display_name").to_s.downcase == "learning" && p.pager }
                    .sort_by { |p| p.pager.page }
  next if pages.empty?

  per_page = site.config.fetch("learning_per_page")
  groups = pages.flat_map { |p| p.pager.posts }.each_slice(per_page).to_a
  raise "Learning page size must be at least the category page size" if groups.size > pages.size

  paths = pages.map { |p| p.pager.page_path.delete_suffix("index.html") }
  pages.each_with_index do |page, i|
    if i < groups.size
      page.data["learning_posts"] = groups[i]
      page.data["news_previous"] = paths[i - 1] if i.positive?
      page.data["news_next"] = paths[i + 1] if i + 1 < groups.size
    else
      url = paths[groups.size - 1] + "#learning-news"
      page.data["layout"] = nil
      page.content = %(<meta charset="utf-8"><meta name="robots" content="noindex,nofollow"><meta http-equiv="refresh" content="0;url=#{url}"><a href="#{url}">最近更新</a>)
    end
  end
end
