# frozen_string_literal: true

require "digest"

module Jekyll
  # Publish the exact source from the fenced block, without Markdown transformations.
  class ScriptFile < PageWithoutAFile
    def initialize(site, filename, source)
      super(site, site.source, "code/files", filename + ".txt")
      self.content = source
      data.merge!("layout" => nil, "render_with_liquid" => false, "sitemap" => false)
    end
  end

  class CodeLibrary < Generator
    def generate(site)
      catalog = []
      site.posts.docs.each do |post|
        next unless post.data["archive_scripts"] == true ||
                    post.url.start_with?("/sci-note_posts/20260909-altermagnetic-")
        post.content.gsub("\r\n", "\n").split(/^### /).each do |section|
          name = section.lines.first.to_s.strip
          next unless name.match?(/\A[\w.-]+\.py\z/)
          purpose = section[/^\*\*用途：\*\* (.+)$/, 1].to_s.strip
          expected = section[/\b[a-f0-9]{64}\b/]
          source = section[/^\x60{4}python\n(.*?)^\x60{4}\s*$/m, 1]
          unless source && Digest::SHA256.hexdigest(source) == expected
            raise Errors::FatalException, "Check the archived source and SHA-256 of #{name}"
          end
          site.pages << ScriptFile.new(site, name, source)
          dependencies = source.scan(/^\s*(?:from|import)\s+([a-zA-Z_]\w*)/).flatten.uniq
          libraries = dependencies & %w[numpy pandas scipy sklearn matplotlib joblib sympy xgboost numba tqdm seaborn]
          catalog << { "file" => name, "purpose" => purpose, "libraries" => libraries,
                       "sha" => expected, "page" => post.url, "title" => post.data["title"],
                       "date" => post.data["last_modified_at"] || post.date }
        end
      end
      site.data["scripts"] = catalog
    end
  end
end
