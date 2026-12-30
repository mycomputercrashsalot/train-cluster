// optimizer_worker.go — one shard-serving node of a distributed AdamW,
// in pure Go with the standard library only. It speaks the same wire
// protocol as train_cluster.py's numpy worker: a json header line
// (with a "tensors" list of [dtype, shape] pairs, f4 = little-endian
// float32) followed by the raw tensor bytes. A training rank on any
// hardware, in any language, can drive it — the ranks need no
// collective, they just push weighted float32 gradients.
//
// usage: go run crosslang/optimizer_worker.go --port 8900 --index 1
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"net"
	"os"
	"sort"
	"sync"
)

const optProtocol = 1

type shardState struct {
	p    []float32
	m    []float32
	v    []float32
	acc  []float32
	wsum float64
}

type tensorMeta struct {
	DType string `json:"0"`
	Shape []int  `json:"1"`
}

// the wire header: json decodes [dtype, shape] pairs into a flat slice
type frameHeader struct {
	Op       string          `json:"op"`
	Protocol int             `json:"protocol"`
	Shard    int             `json:"shard"`
	Weight   float64         `json:"weight"`
	Weights  []float64       `json:"weights"`
	Lr       float64         `json:"lr"`
	Wd       float64         `json:"wd"`
	Step     int             `json:"step"`
	Shards   []int           `json:"shards"`
	Tensors  [][]interface{} `json:"tensors"`
	OK       bool            `json:"ok"`
	Error    string          `json:"error"`
	Runtime  string          `json:"runtime"`
	Lang     string          `json:"lang"`
}

var (
	shards     = map[int]*shardState{}
	stepCount  = 0
	shardsLock sync.Mutex
)

func readFrame(r *bufio.Reader) (*frameHeader, [][]float32, error) {
	line, err := r.ReadString('\n')
	if err != nil {
		return nil, nil, err
	}
	var hdr frameHeader
	if err := json.Unmarshal([]byte(line), &hdr); err != nil {
		return nil, nil, err
	}
	var metas [][]interface{}
	if err := json.Unmarshal([]byte(line),
		&struct{ Tensors *[][]interface{} }{&metas}); err != nil {
		return nil, nil, err
	}
	var tensors [][]float32
	for _, meta := range hdr.Tensors {
		shape := toInts(meta[1].([]interface{}))
		n := 1
		for _, d := range shape {
			n *= d
		}
		buf := make([]byte, 4*n)
		if _, err := ioReadFull(r, buf); err != nil {
			return nil, nil, err
		}
		t := make([]float32, n)
		for i := 0; i < n; i++ {
			bits := binary.LittleEndian.Uint32(buf[4*i:])
			t[i] = math.Float32frombits(bits)
		}
		tensors = append(tensors, t)
	}
	return &hdr, tensors, nil
}

func ioReadFull(r *bufio.Reader, buf []byte) (int, error) {
	total := 0
	for total < len(buf) {
		n, err := r.Read(buf[total:])
		total += n
		if err != nil {
			return total, err
		}
	}
	return total, nil
}

func toInts(raw []interface{}) []int {
	out := make([]int, len(raw))
	for i, v := range raw {
		if f, ok := v.(float64); ok {
			out[i] = int(f)
		}
	}
	return out
}

func writeFrame(w *bufio.Writer, hdr map[string]interface{},
	tensors [][]float32) error {
	metas := make([][]interface{}, len(tensors))
	for i, t := range tensors {
		metas[i] = []interface{}{"f4",
			[]interface{}{len(t)}}
	}
	hdr["tensors"] = metas
	line, err := json.Marshal(hdr)
	if err != nil {
		return err
	}
	if _, err := w.Write(append(line, '\n')); err != nil {
		return err
	}
	for _, t := range tensors {
		buf := make([]byte, 4*len(t))
		for i, f := range t {
			binary.LittleEndian.PutUint32(buf[4*i:],
				math.Float32bits(f))
		}
		if _, err := w.Write(buf); err != nil {
			return err
		}
	}
	return w.Flush()
}

func adamw(sh *shardState, lr, wd float64, st int) {
	for i := range sh.p {
		var g float32
		if sh.wsum > 0 {
			g = float32(float64(sh.acc[i]) / sh.wsum)
		}
		sh.m[i] = sh.m[i]*0.9 + g*0.1
		sh.v[i] = sh.v[i]*0.999 + g*g*0.001
		mhat := float64(sh.m[i]) / (1.0 - math.Pow(0.9, float64(st)))
		vhat := float64(sh.v[i]) / (1.0 - math.Pow(0.999, float64(st)))
		sh.p[i] = float32(float64(sh.p[i])*(1.0-lr*wd) -
			lr*(mhat/(math.Sqrt(vhat)+1e-8)))
		sh.acc[i] = 0
	}
	sh.wsum = 0
}

func serve(conn net.Conn) {
	defer conn.Close()
	r := bufio.NewReader(conn)
	w := bufio.NewWriter(conn)
	for {
		hdr, tensors, err := readFrame(r)
		if err != nil {
			return
		}
		shardsLock.Lock()
		switch hdr.Op {
		case "hello":
			if hdr.Protocol != optProtocol {
				writeFrame(w, map[string]interface{}{
					"error": fmt.Sprintf(
						"protocol mismatch: this worker "+
							"speaks %d, the client speaks %d",
						optProtocol, hdr.Protocol)}, nil)
				shardsLock.Unlock()
				continue
			}
			writeFrame(w, map[string]interface{}{
				"ok": true, "protocol": optProtocol,
				"runtime": "go", "lang": "go"}, nil)
		case "shard":
			p := make([]float32, len(tensors[0]))
			copy(p, tensors[0])
			shards[hdr.Shard] = &shardState{
				p: p, m: make([]float32, len(p)),
				v: make([]float32, len(p)),
				acc: make([]float32, len(p))}
			writeFrame(w, map[string]interface{}{"ok": true}, nil)
		case "push":
			sh, ok := shards[hdr.Shard]
			if !ok {
				writeFrame(w, map[string]interface{}{
					"error": fmt.Sprintf(
						"shard %d is not assigned to this "+
							"worker", hdr.Shard)}, nil)
				shardsLock.Unlock()
				continue
			}
			for i := range sh.acc {
				sh.acc[i] += float32(hdr.Weight) * tensors[0][i]
			}
			sh.wsum += hdr.Weight
			writeFrame(w, map[string]interface{}{"ok": true}, nil)
		case "step":
			lr := hdr.Lr
			if lr == 0 {
				lr = 1e-4
			}
			wd := hdr.Wd
			if wd == 0 {
				wd = 0.01
			}
			stepCount++
			ids := sortedShardIDs()
			var out [][]float32
			for _, id := range ids {
				adamw(shards[id], lr, wd, stepCount)
				out = append(out, shards[id].p)
			}
			writeFrame(w, map[string]interface{}{
				"shards": ids, "step": stepCount}, out)
		case "push_all":
			// one round trip for every shard at once
			ok2 := true
			for k, sid := range hdr.Shards {
				sh, found := shards[sid]
				if !found {
					writeFrame(w, map[string]interface{}{
						"error": fmt.Sprintf(
							"shard %d is not assigned to this "+
								"worker", sid)}, nil)
					ok2 = false
					break
				}
				wk := hdr.Weights[k]
				for i := range sh.acc {
					sh.acc[i] += float32(wk) * tensors[k][i]
				}
				sh.wsum += wk
			}
			if ok2 {
				writeFrame(w, map[string]interface{}{"ok": true},
					nil)
			}
		case "params_all":
			ids := sortedShardIDs()
			var out [][]float32
			for _, id := range ids {
				out = append(out, shards[id].p)
			}
			writeFrame(w, map[string]interface{}{
				"shards": ids}, out)
		case "params":
			ids := sortedShardIDs()
			var out [][]float32
			for _, id := range ids {
				out = append(out, shards[id].p)
			}
			writeFrame(w, map[string]interface{}{
				"shards": ids}, out)
		case "zero":
			for _, sh := range shards {
				for i := range sh.acc {
					sh.acc[i] = 0
				}
				sh.wsum = 0
			}
			writeFrame(w, map[string]interface{}{"ok": true}, nil)
		case "get":
			ids := sortedShardIDs()
			var out [][]float32
			for _, id := range ids {
				out = append(out, shards[id].p, shards[id].m,
					shards[id].v)
			}
			writeFrame(w, map[string]interface{}{
				"shards": ids, "step": stepCount}, out)
		case "set":
			stepCount = hdr.Step
			ids := sortedShardIDs()
			for k, id := range ids {
				sh := shards[id]
				copy(sh.p, tensors[3*k])
				copy(sh.m, tensors[3*k+1])
				copy(sh.v, tensors[3*k+2])
				for i := range sh.acc {
					sh.acc[i] = 0
				}
				sh.wsum = 0
			}
			writeFrame(w, map[string]interface{}{"ok": true}, nil)
		default:
			writeFrame(w, map[string]interface{}{
				"error": "unknown op " + hdr.Op}, nil)
		}
		shardsLock.Unlock()
	}
}

func sortedShardIDs() []int {
	ids := make([]int, 0, len(shards))
	for id := range shards {
		ids = append(ids, id)
	}
	sort.Ints(ids)
	return ids
}

func main() {
	port := flag.Int("port", 8900, "listen port")
	index := flag.Int("index", 0, "worker index for logs")
	flag.Parse()
	ln, err := net.Listen("tcp", fmt.Sprintf(":%d", *port))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Printf("[opt %d] go optimizer worker, protocol %d, port %d\n",
		*index, optProtocol, *port)
	for {
		conn, err := ln.Accept()
		if err != nil {
			continue
		}
		go serve(conn)
	}
}
