# frozen_string_literal: true

require "json"

module Jekyll
  # Search one compact text file without fetching every chapter's player data.
  class LessonSearch < Generator
    priority :lowest

    def generate(site)
      terms = site.data.fetch("concept_index").fetch("terms")
      definitions = terms.to_h { |key, entry| [entry.fetch("definition"), key] }
      scenes = {}
      special = {}
      Dir.glob(site.in_source_dir("assets", "lessons", "*.json")).sort.each do |path|
        clips = JSON.parse(File.read(path, encoding: "UTF-8"))
        clips.each do |key, clip|
          if clip["special"]
            owner = clips.keys.find { |k| k.match?(/\At-.+-1\z/) && clips[k].fetch("more").include?(key) }
            raise "Missing graph link for #{key}" unless owner
            special[key] = [owner, clip.fetch("title")]
          end

          clip.fetch("cues").each do |at, heading, body|
            # Repeated neighbor definitions share a search result. Prefer the
            # named term's own scene, then the surrounding chapter.
            signature = [heading, body]
            rank = if at.zero? && key.start_with?("t-")
                     0
                   elsif key.start_with?("c-")
                     1
                   else
                     2
                   end
            next if scenes.key?(signature) && scenes[signature].first <= rank

            first, detail = body.split("\n", 2)
            ref = definitions[first]
            scenes[signature] = [rank, key, at, heading, ref ? [ref, detail] : body]
          end
        end
      end
      chapters = site.collections.fetch("knowledge").docs.to_h do |doc|
        [doc.basename_without_ext, Array(doc.data["thread"]).map(&:last)]
      end
      site.data["lesson_search"] = {
        "chapters" => chapters, "special" => special,
        "cues" => scenes.values.map { |row| row.drop(1) }
      }
    end
  end
end
