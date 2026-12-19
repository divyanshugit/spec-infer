CXX = clang++
CXXFLAGS = -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -fPIC
FRAMEWORKS = -framework Metal -framework Foundation -framework MetalPerformanceShaders
BUILD_DIR = build

OBJS = $(BUILD_DIR)/metal_ctx.o $(BUILD_DIR)/modernbert_engine.o $(BUILD_DIR)/deberta_engine.o $(BUILD_DIR)/xlmr_engine.o $(BUILD_DIR)/qwen3_engine.o $(BUILD_DIR)/c_api.o

all: $(BUILD_DIR)/libinfopt.dylib $(BUILD_DIR)/bench_cli

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/metal_ctx.o: metal_ctx.mm metal_ctx.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/modernbert_engine.o: modernbert_engine.mm modernbert_engine.h metal_ctx.h weight_loader.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/deberta_engine.o: deberta_engine.mm deberta_engine.h metal_ctx.h weight_loader.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/xlmr_engine.o: xlmr_engine.mm xlmr_engine.h metal_ctx.h weight_loader.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/qwen3_engine.o: qwen3_engine.mm qwen3_engine.h metal_ctx.h weight_loader.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/c_api.o: c_api.mm c_api.h modernbert_engine.h deberta_engine.h xlmr_engine.h qwen3_engine.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/libinfopt.dylib: $(OBJS)
	$(CXX) -shared $(CXXFLAGS) $(OBJS) $(FRAMEWORKS) -o $@

$(BUILD_DIR)/bench_cli: bench_cli.mm $(BUILD_DIR)/metal_ctx.o $(BUILD_DIR)/modernbert_engine.o $(BUILD_DIR)/deberta_engine.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) bench_cli.mm $(BUILD_DIR)/metal_ctx.o $(BUILD_DIR)/modernbert_engine.o $(BUILD_DIR)/deberta_engine.o $(FRAMEWORKS) -o $@

clean:
	rm -rf $(BUILD_DIR)
