package version

import "fmt"

// Build metadata set via -ldflags at release time.
var (
	Version = "0.1.0-dev"
	Commit  = "none"
	Date    = "unknown"
)

// String returns a formatted version line.
func String() string {
	return fmt.Sprintf("kinetodiff %s (commit=%s, built=%s)", Version, Commit, Date)
}
