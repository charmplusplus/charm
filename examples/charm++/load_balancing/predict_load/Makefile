-include ../../../common.mk
CHARMC = ../../../../bin/charmc $(OPTS)

TARGET = predict_load

all: $(TARGET)

$(TARGET): $(TARGET).o
	$(CHARMC) -language charm++ -module CommonLBs -o $@ $^

$(TARGET).decl.h: $(TARGET).ci
	$(CHARMC) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h
	$(CHARMC) -c $<

test: $(TARGET)
	$(call run, +p4 ./$(TARGET) +balancer GreedyLB)

testp: $(TARGET)
	$(call run, +p$(P) ./$(TARGET) +balancer GreedyLB)

clean:
	rm -f $(TARGET) *.decl.h *.def.h *.o charmrun
