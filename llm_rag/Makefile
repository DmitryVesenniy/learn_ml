run_qdrant:
	docker run -p 6333:6333 qdrant/qdrant

run_elasticsearch:
	docker run -d \
	  --name elasticsearch \
	  -p 9200:9200 \
	  -p 9300:9300 \
	  -e "discovery.type=single-node" \
	  docker.elastic.co/elasticsearch/elasticsearch:8.19.1